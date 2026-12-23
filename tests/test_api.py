# test_api.py: verifies the HTTP contract for validation, authentication, limits, and failures

from dataclasses import replace
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx
import openai
import pytest

from rag_pipeline.api import create_app
from rag_pipeline.config import Settings
from rag_pipeline.errors import ConfigurationError, describe_error
from rag_pipeline.models import AnswerResponse, CompareResponse, ConfidenceBreakdown
from rag_pipeline.storage import KnowledgeBase

KEY = "k" * 32
HEADERS = {"X-API-Key": KEY}
OPENAI_REQUEST = httpx.Request("POST", "https://openai.test")


# Build a valid answer that echoes the validated request.
def _answer(question, retrieval_mode="hybrid", thread_id=None):
    return AnswerResponse(
        question=question, answer="Yes [1].", retrieval_mode=retrieval_mode, citations=[],
        retrieved_chunks=[], confidence=0.5,
        confidence_breakdown=ConfidenceBreakdown(
            retrieval_confidence=0.5, citation_coverage=0.5, answer_completeness=0.5
        ),
        insufficient_context=False, documents_to_check=[], thread_id=thread_id,
    )


# Create an authenticated client whose service has no external dependencies.
def _client(tmp_path, ask=_answer, embed=None):
    settings = replace(
        Settings.from_env(), app_env="production", api_key=KEY, openai_api_key="test",
        data_dir=tmp_path, max_upload_bytes=1000, cors_origins=("http://ui.test",),
    )
    service = SimpleNamespace(
        ask=ask,
        compare=lambda question, thread_id: CompareResponse(
            hybrid=ask(question, "hybrid", thread_id), dense=ask(question, "dense", thread_id)
        ),
        knowledge_base=KnowledgeBase(settings, SimpleNamespace(embed_documents=embed)),
    )
    return TestClient(
        create_app(settings, service), headers=HEADERS, raise_server_exceptions=False
    )


# Verify callers that omit a thread identifier never share a conversation.
def test_default_threads_are_unique(tmp_path):
    client = _client(tmp_path)
    ids = {client.post("/v1/ask", json={"question": "q"}).json()["thread_id"] for _ in range(2)}
    assert len(ids) == 2
    assert set(client.post("/v1/compare", json={"question": "q"}).json()) == {"hybrid", "dense"}


# Verify malformed questions, identifiers, and unknown fields are rejected.
@pytest.mark.parametrize("change", [
    {"question": "  "}, {"question": "x" * 4001}, {"thread_id": "../x"},
    {"retrieval_mode": "other"}, {"mode": "dense"},
])
def test_invalid_requests_are_rejected(tmp_path, change):
    assert _client(tmp_path).post("/v1/ask", json={"question": "q", **change}).status_code == 422


# Verify service failures map to stable statuses without leaking internal details.
@pytest.mark.parametrize("error, status", [
    (openai.APITimeoutError(OPENAI_REQUEST), 504),
    (openai.APIConnectionError(request=OPENAI_REQUEST), 502),
    (openai.RateLimitError("secret", response=httpx.Response(429, request=OPENAI_REQUEST), body=None), 503),
    (ConfigurationError("OPENAI_API_KEY is required."), 503),
    (OSError("secret"), 500),
    (ValueError("secret"), 500),
])
def test_failures_use_the_shared_error_contract(tmp_path, error, status):
    def fail(*args):
        raise error

    client = _client(tmp_path, ask=fail)
    for path in ("/v1/ask", "/v1/compare"):
        response = client.post(path, json={"question": "q"})
        assert response.status_code == status
        assert isinstance(response.json()["detail"], str)
        assert "secret" not in response.text


# Verify connection, timeout, and credential failures each give the relevant advice.
def test_openai_failures_give_relevant_advice():
    response = httpx.Response(401, request=OPENAI_REQUEST)
    connection = describe_error(openai.APIConnectionError(request=OPENAI_REQUEST))[1]
    timeout = describe_error(openai.APITimeoutError(OPENAI_REQUEST))[1]
    credentials = describe_error(
        openai.AuthenticationError("secret", response=response, body=None)
    )[1]
    assert "Could not reach OpenAI" in connection and "OPENAI_API_KEY" not in connection
    assert "timed out" in timeout
    assert "OPENAI_API_KEY" in credentials and "secret" not in credentials


# Verify a non-ASCII key is rejected normally instead of crashing the comparison.
def test_non_ascii_key_is_unauthorized(tmp_path):
    response = _client(tmp_path).get("/v1/documents", headers={"X-API-Key": b"\xe9"})
    assert response.status_code == 401


# Verify streamed bodies without a declared length are limited and stay readable cross-origin.
def test_streamed_oversize_body_returns_413_with_cors(tmp_path):
    response = _client(tmp_path).post(
        "/v1/ask",
        content=(b"x" * 65536 for _ in range(20)),
        headers={"Content-Type": "application/json", "Origin": "http://ui.test"},
    )
    assert response.status_code == 413
    assert response.headers["access-control-allow-origin"] == "http://ui.test"


# Verify rejected uploads explain the problem and leave nothing in the source archive.
@pytest.mark.parametrize("name, content, status", [
    ("a.exe", b"MZ", 422), ("a.pdf", b"not a pdf", 422), ("a.md", b"\xff\xfe\x00", 422),
    ("a.md", b"", 422), ("a.md", b"x" * 1001, 413),
])
def test_rejected_uploads_are_not_archived(tmp_path, name, content, status):
    response = _client(tmp_path).post("/v1/ingest", files={"file": (name, content)})
    assert response.status_code == status
    assert not list((tmp_path / "raw").iterdir())


# Verify upload names are reduced to a printable basename before they are stored.
def test_upload_name_is_sanitized(tmp_path):
    import numpy as np

    client = _client(tmp_path, embed=lambda texts: np.ones((len(texts), 4), dtype=np.float32))
    response = client.post("/v1/ingest", files={"file": ("../../dir\\guide.md", b"# A\ntext")})
    assert response.status_code == 200
    assert response.json()["document"]["source"] == "guide.md"


# Verify configured secrets never appear when settings are logged.
def test_settings_repr_hides_secrets():
    settings = replace(Settings.from_env(), api_key="hidden-a", openai_api_key="hidden-b")
    assert "hidden" not in repr(settings)
