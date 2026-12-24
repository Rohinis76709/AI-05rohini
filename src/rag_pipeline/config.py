# config.py: loads validated runtime settings from environment variables and .env

from collections.abc import Callable
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv

from rag_pipeline.errors import ConfigurationError


Number = TypeVar("Number", int, float)


# Load local environment values without overriding values supplied by the process.
load_dotenv()


# Parse a boolean environment setting strictly instead of silently disabling a feature.
def _read_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ConfigurationError(f"{name} must be true or false.")


# Parse a numeric environment setting and name the variable when it is malformed.
def _read_number(name: str, default: Number, parse: Callable[[str], Number]) -> Number:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return parse(value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a valid {parse.__name__}.") from error


# Store the configuration shared by the API, indexer, evaluator, and dashboard.
@dataclass(frozen=True)
class Settings:
    app_env: str
    openai_api_key: str | None = field(repr=False)
    chat_model: str
    embedding_model: str
    api_key: str | None = field(repr=False)
    data_dir: Path
    chunk_size: int
    chunk_overlap: int
    semantic_similarity_threshold: float
    deduplication_threshold: float
    dense_weight: float
    sparse_weight: float
    rrf_k: int
    dense_top_k: int
    sparse_top_k: int
    rerank_top_k: int
    final_top_k: int
    reranker_enabled: bool
    reranker_model: str
    min_retrieval_confidence: float
    max_upload_bytes: int
    cors_origins: tuple[str, ...]

    # Read configuration values and reject unsafe or inconsistent settings early.
    @classmethod
    def from_env(cls) -> "Settings":
        settings = cls(
            app_env=os.getenv("APP_ENV", "development").strip().lower(),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            chat_model=os.getenv("OPENAI_CHAT_MODEL", "gemini-3.5-flash-lite"),
            embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "gemini-embedding-2"),
            api_key=os.getenv("API_KEY") or None,
            data_dir=Path(os.getenv("DATA_DIR", "data/runtime")).expanduser(),
            chunk_size=_read_number("CHUNK_SIZE", 900, int),
            chunk_overlap=_read_number("CHUNK_OVERLAP", 150, int),
            semantic_similarity_threshold=_read_number("SEMANTIC_SIMILARITY_THRESHOLD", 0.72, float),
            deduplication_threshold=_read_number("DEDUPLICATION_THRESHOLD", 0.95, float),
            dense_weight=_read_number("DENSE_WEIGHT", 0.7, float),
            sparse_weight=_read_number("SPARSE_WEIGHT", 0.3, float),
            rrf_k=_read_number("RRF_K", 60, int),
            dense_top_k=_read_number("DENSE_TOP_K", 10, int),
            sparse_top_k=_read_number("SPARSE_TOP_K", 10, int),
            rerank_top_k=_read_number("RERANK_TOP_K", 20, int),
            final_top_k=_read_number("FINAL_TOP_K", 5, int),
            reranker_enabled=_read_bool("RERANKER_ENABLED", True),
            reranker_model=os.getenv(
                "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
            ),
            min_retrieval_confidence=_read_number("MIN_RETRIEVAL_CONFIDENCE", 0.4, float),
            max_upload_bytes=_read_number("MAX_UPLOAD_BYTES", 10 * 1024 * 1024, int),
            cors_origins=tuple(
                origin.strip()
                for origin in os.getenv("CORS_ORIGINS", "http://localhost:8501").split(",")
                if origin.strip()
            ),
        )
        if settings.chunk_size <= 0 or not 0 <= settings.chunk_overlap < settings.chunk_size:
            raise ConfigurationError("CHUNK_SIZE must be positive and CHUNK_OVERLAP smaller than CHUNK_SIZE.")
        if settings.dense_weight < 0 or settings.sparse_weight < 0:
            raise ConfigurationError("Retrieval weights cannot be negative.")
        if settings.dense_weight + settings.sparse_weight <= 0:
            raise ConfigurationError("At least one retrieval weight must be positive.")
        numeric_settings = (
            settings.dense_weight,
            settings.sparse_weight,
            settings.semantic_similarity_threshold,
            settings.deduplication_threshold,
            settings.min_retrieval_confidence,
        )
        if not all(math.isfinite(value) for value in numeric_settings):
            raise ConfigurationError("Retrieval weights and thresholds must be finite numbers.")
        if not 0 < settings.deduplication_threshold <= 1:
            raise ConfigurationError("DEDUPLICATION_THRESHOLD must be in (0, 1].")
        if not 0 < settings.semantic_similarity_threshold <= 1:
            raise ConfigurationError("SEMANTIC_SIMILARITY_THRESHOLD must be in (0, 1].")
        if not 0 <= settings.min_retrieval_confidence <= 1:
            raise ConfigurationError("MIN_RETRIEVAL_CONFIDENCE must be in [0, 1].")
        if settings.final_top_k < 1 or settings.rerank_top_k < settings.final_top_k:
            raise ConfigurationError("RERANK_TOP_K must be at least FINAL_TOP_K, which must be positive.")
        if settings.dense_top_k < 1 or settings.sparse_top_k < 1 or settings.rrf_k < 1:
            raise ConfigurationError("Dense/sparse top-k and RRF_K must be positive.")
        if settings.app_env not in {"development", "test", "production"}:
            raise ConfigurationError("APP_ENV must be development, test, or production.")
        if settings.max_upload_bytes <= 0:
            raise ConfigurationError("MAX_UPLOAD_BYTES must be positive.")
        if settings.app_env == "production" and "*" in settings.cors_origins:
            raise ConfigurationError("Production CORS_ORIGINS must not contain '*'.")
        return settings

    # Prevent an accidentally public API or unconfigured production model from starting.
    def validate_production(self) -> None:
        if self.app_env == "production" and not self.api_key:
            raise ConfigurationError("API_KEY is required when APP_ENV=production.")
        if self.app_env == "production" and self.api_key and len(self.api_key) < 32:
            raise ConfigurationError("Production API_KEY must contain at least 32 characters.")
        if self.app_env == "production" and not self.openai_api_key:
            raise ConfigurationError("OPENAI_API_KEY is required when APP_ENV=production.")
