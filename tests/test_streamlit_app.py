# test_streamlit_app.py: verifies the Streamlit Cloud entrypoint without external API calls

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from rag_pipeline.models import AnswerResponse
from rag_pipeline.service import RAGService

ENTRYPOINT = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


# Isolate each run from local secrets, .env values, and the developer's own index.
@pytest.fixture(autouse=True)
def cloud_environment(monkeypatch, tmp_path):
    for name in ("OPENAI_API_KEY", "STREAMLIT_API_URL"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("RAG_EMBEDDED", "true")
    monkeypatch.setenv("RERANKER_ENABLED", "false")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))


# Submit one question through the dashboard form.
def _ask(app: AppTest, question: str) -> AppTest:
    app.text_area[0].set_value(question)
    return app.button[0].click().run()


# Verify a missing key produces guidance instead of a startup or submission crash.
def test_app_starts_and_reports_missing_key():
    app = AppTest.from_file(ENTRYPOINT, default_timeout=60).run()
    assert not app.exception
    assert "OPENAI_API_KEY" in app.warning[0].value
    assert not app.button[0].disabled
    _ask(app, "How are incidents escalated?")
    assert not app.exception
    assert "OPENAI_API_KEY" in app.error[0].value


# Verify embedded answers render and separate visitors never share a conversation thread.
def test_embedded_answers_use_a_thread_per_visitor(monkeypatch):
    threads = []

    def fake_ask(self, question, retrieval_mode="hybrid", thread_id=""):
        threads.append(thread_id)
        return AnswerResponse(
            question=question, answer="Page the on-call engineer.",
            retrieval_mode=retrieval_mode, citations=[], retrieved_chunks=[], confidence=0.9,
            confidence_breakdown={}, insufficient_context=False, documents_to_check=[],
            thread_id=thread_id,
        )

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(RAGService, "ask", fake_ask)
    monkeypatch.setattr("rag_pipeline.seed.index_samples", lambda *args, **kwargs: [])
    for _ in range(2):
        app = AppTest.from_file(ENTRYPOINT, default_timeout=60).run()
        _ask(app, "How are incidents escalated?")
        assert not app.exception and not app.error
        assert any("on-call" in item.value for item in app.markdown)
    assert len(set(threads)) == 2
