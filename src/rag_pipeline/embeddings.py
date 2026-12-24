# embeddings.py: provides Gemini embeddings and deterministic normalization helpers

from collections.abc import Sequence
import numpy as np
from langchain_openai import ChatOpenAI

from rag_pipeline.config import Settings
from rag_pipeline.errors import ConfigurationError

# Send OpenAI-client requests to Google's OpenAI-compatible Gemini endpoint.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Wait out short free-tier rate limits, backing off for about 15 seconds in total.
MAX_RETRIES = 5


# Define the small interface used by semantic chunking, indexing, and query retrieval.
class EmbeddingProvider:
    # Embed a batch of text strings as a two-dimensional float32 matrix.
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    # Embed one query as a one-dimensional float32 vector.
    def embed_query(self, text: str) -> np.ndarray:
        raise NotImplementedError


# Create the interview-rule one-line Gemini chat helper for shared application use.
def llm() -> ChatOpenAI: return ChatOpenAI(model=Settings.from_env().chat_model, temperature=0, timeout=60, base_url=GEMINI_BASE_URL, max_retries=MAX_RETRIES)


# Wrap Gemini's OpenAI-compatible embeddings endpoint behind the local interface.
class OpenAIEmbeddingProvider(EmbeddingProvider):
    # Initialize the OpenAI embeddings client without embedding or downloading anything.
    def __init__(self, settings: Settings):
        if not settings.openai_api_key:
            raise ConfigurationError("OPENAI_API_KEY is required for embedding and generation.")
        from langchain_openai import OpenAIEmbeddings

        self.client = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
            timeout=60,
            base_url=GEMINI_BASE_URL,
            max_retries=MAX_RETRIES,
            # Gemini expects text, not the OpenAI token IDs LangChain sends by default.
            check_embedding_ctx_length=False,
            # gemini-embedding-2 can merge a multi-text request into one vector, so send one each.
            chunk_size=1,
        )

    # Embed documents in bounded batches to avoid oversized API requests.
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors: list[list[float]] = []
        for offset in range(0, len(texts), 128):
            vectors.extend(self.client.embed_documents(list(texts[offset : offset + 128])))
        return np.asarray(vectors, dtype=np.float32)

    # Embed one question and return the normalized numeric representation.
    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(self.client.embed_query(text), dtype=np.float32)
