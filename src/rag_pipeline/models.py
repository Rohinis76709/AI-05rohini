# models.py: defines typed document, retrieval, citation, and API response objects

from typing import Annotated, Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator

RetrievalMode = Literal["hybrid", "dense", "sparse"]


# Create an unguessable conversation identifier so callers never share history by default.
def new_thread_id() -> str:
    return uuid.uuid4().hex


# Append new checkpoint history while retaining only the most recent 20 exchanges.
def merge_history(previous: list[str], update: list[str]) -> list[str]:
    return (previous + update)[-40:]


# Preserve source and chunking provenance for every indexed text chunk.
class Chunk(BaseModel):
    chunk_id: str
    text: str
    source: str
    source_sha256: str
    chunk_index: int
    section_heading: str | None = None
    page_number: int | None = None
    chunking_strategy: Literal["fixed", "recursive", "semantic"]
    character_count: int


# Represent one ranked chunk and retain scores from each retrieval stage.
class RetrievedChunk(BaseModel):
    chunk: Chunk
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    rank: int


# Record whether an individual claim is supported by its cited chunk.
class CitationCheck(BaseModel):
    claim: str
    citation_number: int | None
    source: str | None = None
    verified: bool
    rationale: str


# Keep graph state Pydantic-typed for predictable LangGraph transitions.
class AnswerState(BaseModel):
    question: str
    thread_id: str = "chat_session_1"
    retrieval_mode: RetrievalMode = "hybrid"
    history: Annotated[list[str], merge_history] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    answer: str = ""
    citation_checks: list[CitationCheck] = Field(default_factory=list)
    retrieval_confidence: float = 0.0
    citation_coverage: float = 0.0
    answer_completeness: float = 0.0
    confidence: float = 0.0
    insufficient_context: bool = False
    documents_to_check: list[str] = Field(default_factory=list)


# Validate one question identically for the HTTP API and the embedded dashboard.
class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4000)
    retrieval_mode: RetrievalMode = Field(
        default="hybrid", description="Ignored by /v1/compare, which runs hybrid and dense."
    )
    thread_id: str = Field(
        default_factory=new_thread_id,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._-]+$",
        description="Send the thread_id from an earlier response to continue that conversation.",
    )

    # Reject whitespace-only prompts.
    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("Question cannot be blank.")
        return question


# Expose the three bounded signals that make up the overall confidence score.
class ConfidenceBreakdown(BaseModel):
    retrieval_confidence: float = Field(ge=0, le=1)
    citation_coverage: float = Field(ge=0, le=1)
    answer_completeness: float = Field(ge=0, le=1)


# Return source citations, scores, and retrieval evidence to API clients.
class AnswerResponse(BaseModel):
    question: str
    answer: str
    retrieval_mode: RetrievalMode
    citations: list[CitationCheck]
    retrieved_chunks: list[RetrievedChunk]
    confidence: float = Field(ge=0, le=1)
    confidence_breakdown: ConfidenceBreakdown
    insufficient_context: bool
    documents_to_check: list[str]
    thread_id: str


# Return hybrid and dense-only answers to the same question.
class CompareResponse(BaseModel):
    hybrid: AnswerResponse
    dense: AnswerResponse


# Expose one document's indexed and source-file provenance.
class DocumentInfo(BaseModel):
    source: str
    source_sha256: str
    bytes: int
    chunk_count: int
    chunking_strategy: str
    ingested_at: str


# Describe what ingestion changed, including duplicates skipped by cosine similarity.
class IngestionResult(BaseModel):
    document: DocumentInfo
    inserted_chunks: int
    duplicate_chunks_skipped: int


# Share one independent judgment result for evaluation metrics.
class EvaluationScore(BaseModel):
    score: float = Field(ge=0, le=1)
    rationale: str
