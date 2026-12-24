# test_streamlit_app.py: verifies the dashboard in embedded and API modes without external calls

import os
from pathlib import Path

import pytest
import requests
import streamlit as st
from streamlit import config as streamlit_config
from streamlit.runtime.secrets import Secrets
from streamlit.testing.v1 import AppTest

from rag_pipeline.models import (
    AnswerResponse,
    Chunk,
    CitationCheck,
    ConfidenceBreakdown,
    RetrievedChunk,
)
from rag_pipeline.service import RAGService
from rag_pipeline.storage import KnowledgeBase

ENTRYPOINT = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


# Isolate each run from local secrets, .env values, and the developer's own index.
@pytest.fixture(autouse=True)
def cloud_environment(monkeypatch, tmp_path):
    for name in ("OPENAI_API_KEY", "STREAMLIT_API_URL", "STREAMLIT_API_KEY"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("RAG_EMBEDDED", "true")
    monkeypatch.setenv("RERANKER_ENABLED", "false")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    # Point Streamlit at a temporary secrets file so that the developer's real one is never read.
    path = tmp_path / "secrets.toml"
    original = streamlit_config.get_option("secrets.files")
    streamlit_config.set_option("secrets.files", [str(path)])
    monkeypatch.setattr(st, "secrets", Secrets())
    yield path
    streamlit_config.set_option("secrets.files", original)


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
    assert [tab.label for tab in app.tabs] == [
        "Local file", "Environment variable", "Streamlit Cloud"
    ]
    assert any(".streamlit/secrets.toml" in item.value for item in app.markdown)
    assert all("OPENAI_API_KEY" in item.value for item in app.code)
    assert app.chat_input[0].disabled
    assert "How do we escalate a SEV1 incident?" not in [item.label for item in app.button]


# Verify the key is found at the top level of the secrets or below a section header.
@pytest.mark.parametrize("header", ["", "[general]\n"])
def test_key_is_read_from_streamlit_secrets(cloud_environment, header):
    cloud_environment.write_text(f'{header}OPENAI_API_KEY = " test-key "', encoding="utf-8")
    app = _start()
    assert not app.chat_input[0].disabled and not app.error
    assert os.environ["OPENAI_API_KEY"] == "test-key"


# Verify unusable secrets are explained without showing their contents.
@pytest.mark.parametrize("content, expected", [
    ("OPENAI_API_KEY = private-value", "not valid TOML (line 1)"),
    ('OPENAI_API_KEY = ""', "missing or empty"),
    ('GEMINI_KEY = "private-value"', "missing or empty"),
])
def test_unusable_secrets_are_explained(cloud_environment, content, expected):
    cloud_environment.write_text(content, encoding="utf-8")
    app = _start()
    assert app.chat_input[0].disabled
    assert expected in app.error[0].value and "private-value" not in app.error[0].value


# Verify answers accumulate in one thread that separate visitors never share.
def test_conversation_is_kept_per_visitor(threads):
    first, second = _start(), _start()
    first.chat_input[0].set_value("One?").run()
    first.chat_input[0].set_value("Two?").run()
    second.chat_input[0].set_value("Three?").run()
    assert not first.exception and not first.error
    assert len(first.chat_message) == 4 and len(second.chat_message) == 2
    assert threads[0] == threads[1] != threads[2]
    assert any("costs \\$5 :primary-badge[1]" in item.value for item in first.markdown)
    _button(first, "New conversation").click().run()
    assert not first.chat_message
    first.chat_input[0].set_value("Four?").run()
    assert threads[3] not in threads[:3]


# Verify suggested questions run and comparison shows both retrieval modes.
def test_suggestion_and_comparison(threads):
    app = _start()
    app.radio[0].set_value("compare").run()
    _button(app, "How do we escalate a SEV1 incident?").click().run()
    assert not app.exception and not app.error
    assert [tab.label for tab in app.tabs] == ["Side by side", "Hybrid", "Semantic"]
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


# Verify each search mode explains itself and reaches the service unchanged.
@pytest.mark.parametrize("mode, label", [
    ("hybrid", "Hybrid"), ("dense", "Semantic"), ("sparse", "Keyword"),
])
def test_search_modes_reach_the_service(threads, mode, label):
    app = _start()
    app.radio[0].set_value(mode).run()
    assert app.sidebar.caption[0].value
    app.chat_input[0].set_value("One?").run()
    assert not app.exception and not app.error
    assert any(f"{mode} answer" in item.value for item in app.markdown)


# Verify sources, citation checks, and scores render, including text that looks like markup.
def test_evidence_cards_render_every_detail(monkeypatch, threads):
    chunk = Chunk(
        chunk_id="one", text="Costs $5 or $6.", source="policy.pdf", source_sha256="a" * 64,
        chunk_index=0, section_heading="Pricing", page_number=2,
        chunking_strategy="recursive", character_count=15,
    )
    original = RAGService.ask

    def with_evidence(self, *args, **kwargs):
        return original(self, *args, **kwargs).model_copy(update={
            "retrieved_chunks": [RetrievedChunk(chunk=chunk, dense_score=0.5, rank=1)],
            "citations": [
                CitationCheck(claim="A", citation_number=1, source="policy.pdf", verified=True, rationale="Yes."),
                CitationCheck(claim="B", citation_number=None, verified=False, rationale="No citation."),
            ],
        })

    monkeypatch.setattr(RAGService, "ask", with_evidence)
    app = _start()
    app.radio[0].set_value("compare").run()
    app.chat_input[0].set_value("One?").run()
    assert not app.exception
    labels = [item.label for item in app.expander]
    assert labels.count("Sources (1)") == 4
    assert labels.count("Citation checks (1 of 2 supported)") == 4
    assert labels.count("Retrieval scores") == 4
    text = [item.value for item in app.markdown]
    assert any("policy.pdf" in item and "Pricing · page 2" in item for item in text)
    assert "Costs \\$5 or \\$6." in text
    assert list(app.dataframe[0].value.columns) == ["#", "Source", "Semantic", "Fusion"]


# Verify a failed document count never discards an answer that already arrived.
def test_document_count_failure_keeps_the_answer(monkeypatch, threads):
    def fail(self):
        raise OSError("/srv/private/path")

    monkeypatch.setattr(KnowledgeBase, "list_documents", fail)
    app = _start()
    app.chat_input[0].set_value("One?").run()
    assert not app.exception and not app.error
    assert any("hybrid answer" in item.value for item in app.markdown)
    _button(app, "Load list").click().run()
    assert "/srv" not in app.error[0].value


# Verify an unreachable API explains how to start it and blocks questions.
def test_offline_api_shows_start_instructions(monkeypatch):
    def refuse(*args, **kwargs):
        raise requests.ConnectionError

    monkeypatch.setenv("RAG_EMBEDDED", "")
    monkeypatch.setenv("STREAMLIT_API_URL", "http://offline.test")
    monkeypatch.setattr(requests, "get", refuse)
    app = _start()
    assert "uvicorn" in app.code[0].value
    assert app.chat_input[0].disabled
