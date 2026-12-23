# test_streamlit_app.py: verifies the dashboard in embedded and API modes without external calls

from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from rag_pipeline.models import AnswerResponse, ConfidenceBreakdown
from rag_pipeline.service import RAGService

ENTRYPOINT = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


# Isolate each run from local secrets, .env values, and the developer's own index.
@pytest.fixture(autouse=True)
def cloud_environment(monkeypatch, tmp_path):
    for name in ("OPENAI_API_KEY", "STREAMLIT_API_URL", "STREAMLIT_API_KEY"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("RAG_EMBEDDED", "true")
    monkeypatch.setenv("RERANKER_ENABLED", "false")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))


# Replace retrieval and model calls while recording the conversation thread of each request.
@pytest.fixture
def threads(monkeypatch):
    seen = []

    def fake_ask(self, question, retrieval_mode="hybrid", thread_id=None):
        seen.append(thread_id)
        return AnswerResponse(
            question=question, answer=f"{retrieval_mode} answer costs $5 [1].",
            retrieval_mode=retrieval_mode, citations=[], retrieved_chunks=[], confidence=0.9,
            confidence_breakdown=ConfidenceBreakdown(
                retrieval_confidence=0.9, citation_coverage=1, answer_completeness=0.8
            ),
            insufficient_context=False, documents_to_check=[], thread_id=thread_id,
        )

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(RAGService, "ask", fake_ask)
    monkeypatch.setattr("rag_pipeline.seed.index_samples", lambda *args, **kwargs: [])
    return seen


# Start the entrypoint and require a clean first render.
def _start() -> AppTest:
    app = AppTest.from_file(ENTRYPOINT, default_timeout=60).run()
    assert not app.exception
    return app


# Find a sidebar or main-page button by its visible label.
def _button(app: AppTest, label: str):
    return next(item for item in app.button if item.label == label)


# Verify a missing key produces guidance and disables input instead of crashing.
def test_missing_key_shows_setup_guidance():
    app = _start()
    assert "OPENAI_API_KEY" in app.warning[0].value
    assert app.chat_input[0].disabled


# Verify answers accumulate in one thread that separate visitors never share.
def test_conversation_is_kept_per_visitor(threads):
    first, second = _start(), _start()
    first.chat_input[0].set_value("One?").run()
    first.chat_input[0].set_value("Two?").run()
    second.chat_input[0].set_value("Three?").run()
    assert not first.exception and not first.error
    assert len(first.chat_message) == 4 and len(second.chat_message) == 2
    assert threads[0] == threads[1] != threads[2]
    assert any("costs \\$5 :violet-badge[1]" in item.value for item in first.markdown)
    _button(first, "New conversation").click().run()
    assert not first.chat_message
    first.chat_input[0].set_value("Four?").run()
    assert threads[3] not in threads[:3]


# Verify suggested questions run and comparison shows both retrieval modes.
def test_suggestion_and_comparison(threads):
    app = _start()
    app.selectbox[0].set_value("compare").run()
    _button(app, "How do we escalate a SEV1 incident?").click().run()
    assert not app.exception and not app.error
    assert [tab.label for tab in app.tabs] == ["Hybrid", "Semantic only"]
    assert [thread.rsplit("-", 1)[1] for thread in threads] == ["hybrid", "dense"]


# Verify unexpected failures stay in the conversation without exposing internal details.
def test_failure_is_shown_without_internals(monkeypatch, threads):
    def fail(*args, **kwargs):
        raise OSError("/srv/private/path")

    monkeypatch.setattr(RAGService, "ask", fail)
    app = _start()
    app.chat_input[0].set_value("One?").run()
    assert not app.exception
    assert "could not be completed" in app.error[0].value
    assert "/srv" not in app.error[0].value


# Verify API mode surfaces error details and never sends the configured key to the browser.
def test_api_mode_reports_errors_and_hides_configured_key(monkeypatch):
    sent = []

    def fake_request(method, url, **kwargs):
        sent.append(kwargs.get("headers"))
        response = requests.Response()
        response.status_code = 200 if url.endswith("/healthz") else 401
        response._content = b'{"detail": "A valid X-API-Key header is required."}'
        return response

    monkeypatch.setenv("RAG_EMBEDDED", "")
    monkeypatch.setenv("STREAMLIT_API_URL", "http://api.test")
    monkeypatch.setenv("STREAMLIT_API_KEY", "server-side-key")
    monkeypatch.setattr(requests, "request", fake_request)
    monkeypatch.setattr(requests, "get", lambda url, **kwargs: fake_request("GET", url, **kwargs))
    app = _start()
    assert app.text_input[0].value == ""
    app.chat_input[0].set_value("One?").run()
    assert sent[-1] == {"X-API-Key": "server-side-key"}
    assert app.error[0].value == "A valid X-API-Key header is required."
