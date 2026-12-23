# api.py: exposes authenticated FastAPI endpoints for ingestion, retrieval, and grounded answers

import logging
import secrets
import threading
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from openai import OpenAIError
from pydantic import BaseModel
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rag_pipeline.chunking import ChunkStrategy
from rag_pipeline.config import Settings
from rag_pipeline.documents import safe_filename
from rag_pipeline.errors import describe_error
from rag_pipeline.models import (
    AnswerResponse,
    AskRequest,
    CompareResponse,
    DocumentInfo,
    IngestionResult,
)
from rag_pipeline.service import RAGService

logger = logging.getLogger(__name__)


# Expose one optional API-key header so development can stay frictionless.
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


# Document the one error shape returned by every endpoint except field validation.
class ErrorResponse(BaseModel):
    detail: str


ERROR_RESPONSES = {
    401: {"model": ErrorResponse, "description": "Missing or invalid X-API-Key"},
    502: {"model": ErrorResponse, "description": "The model provider rejected the request"},
    503: {"model": ErrorResponse, "description": "Not configured, or provider quota reached"},
    504: {"model": ErrorResponse, "description": "The model provider timed out"},
}


# Signal an oversized streamed body; FastAPI lets HTTP exceptions pass through body parsing.
class RequestBodyTooLarge(HTTPException):
    def __init__(self) -> None:
        super().__init__(413, "The request body exceeds the configured size limit.")


# Reject oversized requests before multipart parsing can spool an unbounded upload.
class RequestBodyLimitMiddleware:
    # Store separate upload and ordinary-request limits.
    def __init__(self, app: ASGIApp, max_upload_bytes: int):
        self.app = app
        self.max_upload_bytes = max_upload_bytes

    # Count streamed body bytes and return 413 as soon as the route limit is exceeded.
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        is_upload = scope.get("path") == "/v1/ingest" and scope.get("method") == "POST"
        limit = self.max_upload_bytes + 1024 * 1024 if is_upload else 1024 * 1024
        content_length = next(
            (
                value.decode("ascii", errors="ignore")
                for name, value in scope.get("headers", [])
                if name.lower() == b"content-length"
            ),
            None,
        )
        if content_length is not None:
            try:
                declared_length = int(content_length)
            except ValueError:
                response = JSONResponse(
                    {"detail": "Content-Length must be a non-negative integer."},
                    status_code=400,
                )
                await response(scope, receive, send)
                return
            if declared_length < 0:
                response = JSONResponse(
                    {"detail": "Content-Length must be a non-negative integer."},
                    status_code=400,
                )
                await response(scope, receive, send)
                return
            if declared_length > limit:
                response = JSONResponse(
                    {"detail": "The request body exceeds the configured size limit."},
                    status_code=413,
                )
                await response(scope, receive, send)
                return
        received = 0

        # Count each ASGI request message without buffering the complete upload.
        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise RequestBodyTooLarge
            return message

        await self.app(scope, limited_receive, send)


# Build the API and enforce configured API keys outside the health endpoint.
def create_app(settings: Settings | None = None, service: RAGService | None = None) -> FastAPI:
    configured = settings or Settings.from_env()
    configured.validate_production()
    app = FastAPI(
        title="Internal Docs Hybrid RAG",
        version="1.0.0",
        description="Hybrid retrieval with grounded answers, citation verification, and confidence scoring.",
    )
    # The last middleware added runs first, so CORS headers also cover size-limit rejections.
    app.add_middleware(
        RequestBodyLimitMiddleware,
        max_upload_bytes=configured.max_upload_bytes,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(configured.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )
    runtime = service
    runtime_lock = threading.Lock()

    # Log service failures and return the shared {"detail": message} error shape.
    def handle_failure(request: Request, error: Exception) -> JSONResponse:
        status_code, message = describe_error(error)
        if status_code >= 500:
            logger.error("%s %s failed", request.method, request.url.path, exc_info=error)
        return JSONResponse({"detail": message}, status_code=status_code)

    for error_type in (OpenAIError, OSError, RuntimeError, ValueError):
        app.add_exception_handler(error_type, handle_failure)

    # Require a constant-time API key match when an API key is configured.
    def authorize(api_key: Annotated[str | None, Depends(api_key_header)]) -> None:
        # Compare bytes because compare_digest rejects non-ASCII strings.
        if configured.api_key and not secrets.compare_digest(
            (api_key or "").encode("utf-8"), configured.api_key.encode("utf-8")
        ):
            raise HTTPException(status_code=401, detail="A valid X-API-Key header is required.")

    # Build the shared service once, on the first request that needs it.
    def get_runtime() -> RAGService:
        nonlocal runtime
        with runtime_lock:
            if runtime is None:
                runtime = RAGService(configured)
            return runtime

    # Report process readiness without exposing private configuration.
    @app.get("/healthz", tags=["operations"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # Group the authenticated endpoints; plain functions run in FastAPI's worker threads.
    router = APIRouter(
        prefix="/v1", dependencies=[Depends(authorize)], responses=ERROR_RESPONSES
    )

    # Return the current indexed-document inventory.
    @router.get("/documents")
    def documents() -> list[DocumentInfo]:
        return get_runtime().knowledge_base.list_documents()

    # Ingest one bounded Markdown, text, HTML, or PDF upload.
    @router.post("/ingest", responses={413: {"model": ErrorResponse}})
    def ingest(
        file: Annotated[UploadFile, File()],
        strategy: Annotated[ChunkStrategy, Form()] = "recursive",
    ) -> IngestionResult:
        filename = safe_filename(file.filename or "")
        content = file.file.read(configured.max_upload_bytes + 1)
        if len(content) > configured.max_upload_bytes:
            raise HTTPException(
                status_code=413, detail="The uploaded document exceeds the size limit."
            )
        return get_runtime().knowledge_base.ingest(filename, content, strategy)

    # Retrieve and answer one question with source-level evidence and quality scores.
    @router.post("/ask")
    def ask(request: AskRequest) -> AnswerResponse:
        return get_runtime().ask(request.question, request.retrieval_mode, request.thread_id)

    # Run dense-only and hybrid retrieval separately for dashboard comparison.
    @router.post("/compare")
    def compare(request: AskRequest) -> CompareResponse:
        return get_runtime().compare(request.question, request.thread_id)

    app.include_router(router)
    return app


# Export the ASGI application used by Uvicorn and container deployments.
app = create_app()
