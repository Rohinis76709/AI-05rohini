# ui.py: provides the Streamlit chat dashboard for asking questions and inspecting evidence

import html
import logging
import os
from pathlib import Path
import re

import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

# Importing config also loads .env, so local keys are known before the first render.
from rag_pipeline.config import Settings
from rag_pipeline.errors import describe_error
from rag_pipeline.models import AskRequest, new_thread_id

# Pair each search mode with the short explanation shown beneath the selector.
MODES = {
    "hybrid": ("Hybrid", "Combines meaning and exact keywords. Best for most questions."),
    "dense": ("Semantic", "Matches meaning, even when the wording differs."),
    "sparse": ("Keyword", "Matches exact terms, such as error codes and names."),
    "compare": ("Compare", "Answers with Hybrid and Semantic. Uses about twice the model calls."),
}
SUGGESTIONS = (
    ("How do we escalate a SEV1 incident?", ":material/notifications_active:"),
    ("What should I do about error SEARCH-429?", ":material/bug_report:"),
    ("When are production releases scheduled?", ":material/rocket_launch:"),
    ("Which prefixes should feature and bug-fix branches use?", ":material/account_tree:"),
)

st.set_page_config(
    page_title="Hybrid RAG Studio", page_icon=":material/library_books:", layout="centered"
)
st.html(Path(__file__).with_name("ui.css"))

api_url = os.getenv("STREAMLIT_API_URL", "http://localhost:8000").rstrip("/")
# Embedded mode runs the RAG service in this process; streamlit_app.py enables it.
embedded = os.getenv("RAG_EMBEDDED", "").strip().lower() in {"true", "1", "yes"}

# Keep each visitor's conversation private to their own browser session.
st.session_state.setdefault("thread_id", new_thread_id())
st.session_state.setdefault("turns", [])
st.session_state.setdefault("pending", None)
st.session_state.setdefault("documents", None)


# Carry a message that is already safe to show to visitors.
class RequestFailed(Exception):
    pass


# Prefer Streamlit-managed secrets and use deployment environment variables as a fallback.
def _configured_api_key() -> str:
    try:
        return str(st.secrets["api_key"])
    except (KeyError, StreamlitSecretNotFoundError):
        return os.getenv("STREAMLIT_API_KEY", "")


# Build one service per configuration and index any bundled sample not yet stored.
@st.cache_resource(show_spinner=False)
def _load_service(settings):
    from rag_pipeline.seed import index_samples
    from rag_pipeline.service import RAGService

    service = RAGService(settings)
    index_samples(service, skip_indexed=True)
    return service


# Return the embedded service for the current environment settings.
def _service():
    return _load_service(Settings.from_env())


# Probe the API briefly and cache the result so that reruns stay responsive.
@st.cache_data(ttl=15, show_spinner=False)
def _api_online(url: str) -> bool:
    try:
        return requests.get(f"{url}/healthz", timeout=2).ok
    except requests.RequestException:
        return False


# Extract the API's error message, including the list form used for field validation.
def _error_detail(response: requests.Response) -> str:
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        return f"The RAG API returned an unexpected error (HTTP {response.status_code})."
    if isinstance(detail, list):
        return "; ".join(str(item.get("msg", item)) for item in detail)
    return str(detail)


# Call the RAG API and convert every failure into a readable message.
def _call_api(method: str, path: str, payload: dict | None = None):
    headers = {"X-API-Key": api_key} if api_key else {}
    try:
        response = requests.request(
            method, f"{api_url}{path}", json=payload, headers=headers, timeout=(5, 180)
        )
        if not response.ok:
            raise RequestFailed(_error_detail(response))
        return response.json()
    except requests.Timeout as error:
        raise RequestFailed("The RAG API took too long to respond. Try again.") from error
    except requests.ConnectionError as error:
        raise RequestFailed("The RAG API is not reachable. Check that it is running.") from error
    except (requests.RequestException, UnicodeError) as error:
        raise RequestFailed("The RAG API request failed. Check the API key and URL.") from error


# Run embedded work under the same error contract that the API applies.
def _call_service(action):
    try:
        return action(_service())
    except Exception as error:
        logging.getLogger(__name__).error("Embedded RAG request failed", exc_info=error)
        raise RequestFailed(describe_error(error)[1]) from error


# Answer one question, returning the same JSON shape from the API and the embedded service.
def _ask(question: str, mode: str) -> dict:
    compare = mode == "compare"
    request = AskRequest(
        question=question,
        retrieval_mode="hybrid" if compare else mode,
        thread_id=st.session_state.thread_id,
    )
    if not embedded:
        return _call_api("POST", "/v1/compare" if compare else "/v1/ask", request.model_dump())
    if compare:
        result = _call_service(lambda service: service.compare(question, request.thread_id))
    else:
        result = _call_service(lambda service: service.ask(**request.model_dump()))
    return result.model_dump(mode="json")


# Load the indexed document inventory from whichever backend is active.
def _documents() -> list[dict]:
    if not embedded:
        return _call_api("GET", "/v1/documents")
    documents = _call_service(lambda service: service.knowledge_base.list_documents())
    return [item.model_dump(mode="json") for item in documents]


# Queue a suggested question so that it runs like a typed one.
def _queue(question: str) -> None:
    st.session_state.pending = question


# Start an unrelated conversation with a new backend history.
def _reset() -> None:
    st.session_state.update(thread_id=new_thread_id(), turns=[], pending=None)


# Escape dollar signs, which Streamlit would otherwise render as LaTeX.
def _plain(text: str) -> str:
    return text.replace("$", "\\$")


# Render a small section heading with an optional count.
def _section(title: str, count: int | None = None) -> None:
    badge = "" if count is None else f"<span>{count}</span>"
    st.html(f'<p class="section">{html.escape(title)}{badge}</p>')


# Summarize confidence with a word as well as a color.
def _confidence_badge(value: float) -> None:
    if value >= 0.7:
        label, color, icon = "High confidence", "green", ":material/check_circle:"
    elif value >= 0.4:
        label, color, icon = "Medium confidence", "orange", ":material/info:"
    else:
        label, color, icon = "Low confidence", "red", ":material/warning:"
    st.badge(f"{label} · {value:.0%}", color=color, icon=icon)


# List the numbered passages that the answer cites.
def _render_sources(chunks: list[dict], key: str) -> None:
    for position, item in enumerate(chunks):
        chunk = item["chunk"]
        details = [chunk.get("section_heading")]
        if chunk.get("page_number"):
            details.append(f'page {chunk["page_number"]}')
        location = "".join(f" · {_plain(part)}" for part in details if part)
        suffix = "first" if position == 0 else str(position)
        with st.container(key=f"source-{key}-{suffix}"):
            st.markdown(f':primary-badge[{item["rank"]}] **{_plain(chunk["source"])}**{location}')
            st.markdown(_plain(chunk["text"]))


# Show whether each claim is supported by the passage it cites.
def _render_checks(citations: list[dict]) -> None:
    for citation in citations:
        icon = ":green[:material/check_circle:]" if citation["verified"] else ":red[:material/cancel:]"
        status = "Supported" if citation["verified"] else "Not supported"
        source = f' · {_plain(citation["source"])}' if citation["source"] else ""
        st.markdown(f'{icon} **{status}**{source}  \n{_plain(citation["claim"])}')
        st.caption(_plain(citation["rationale"]))


# Show the signals behind the confidence badge and the raw scores of each passage.
def _render_scores(breakdown: dict, chunks: list[dict]) -> None:
    with st.container(horizontal=True):
        st.metric("Retrieval", f'{breakdown["retrieval_confidence"]:.0%}')
        st.metric("Citations", f'{breakdown["citation_coverage"]:.0%}')
        st.metric("Completeness", f'{breakdown["answer_completeness"]:.0%}')
    names = {
        "dense_score": "Semantic",
        "bm25_score": "Keyword",
        "rrf_score": "Fusion",
        "rerank_score": "Rerank",
    }
    used = [field for field in names if any(item[field] is not None for item in chunks)]
    if chunks:
        st.dataframe(
            [
                {"#": item["rank"], "Source": item["chunk"]["source"]}
                | {names[field]: item[field] for field in used}
                for item in chunks
            ],
            column_config={"#": st.column_config.NumberColumn(width=36)}
            | {names[field]: st.column_config.NumberColumn(format="%.3f") for field in used},
            hide_index=True,
            width="stretch",
        )


# Render one answer first, then its confidence and collapsible supporting detail.
def _render_answer(result: dict, key: str) -> None:
    if result["insufficient_context"]:
        st.warning(_plain(result["answer"]), icon=":material/search_off:")
    else:
        st.markdown(re.sub(r"\[(\d+)\]", r":primary-badge[\1]", _plain(result["answer"])))
    chunks, citations = result["retrieved_chunks"], result["citations"]
    with st.container(horizontal=True, gap="small"):
        _confidence_badge(result["confidence"])
        st.badge(MODES[result["retrieval_mode"]][0], color="gray", icon=":material/search:")
    if chunks:
        with st.expander(f"Sources ({len(chunks)})", icon=":material/description:"):
            _render_sources(chunks, key)
    if citations:
        supported = sum(item["verified"] for item in citations)
        with st.expander(
            f"Citation checks ({supported} of {len(citations)} supported)",
            icon=":material/fact_check:",
        ):
            _render_checks(citations)
    with st.expander("Retrieval scores", icon=":material/analytics:"):
        _render_scores(result["confidence_breakdown"], chunks)


# Offer both answers together, or one at a time for reading in full width.
def _render_comparison(result: dict, key: str) -> None:
    together, hybrid, dense = st.tabs(["Side by side", "Hybrid", "Semantic"])
    with together:
        for column, name in zip(st.columns(2, gap="large"), ("hybrid", "dense"), strict=True):
            with column:
                _section(MODES[name][0])
                _render_answer(result[name], f"{key}-pair-{name}")
    with hybrid:
        _render_answer(result["hybrid"], f"{key}-hybrid")
    with dense:
        _render_answer(result["dense"], f"{key}-dense")


# Render the question that heads each exchange.
def _render_question(question: str, key: str) -> None:
    with st.chat_message("user"), st.container(key=f"question-{key}"):
        st.markdown(_plain(question))


# Render one saved exchange, including failed ones.
def _render_turn(turn: dict, key: str) -> None:
    _render_question(turn["question"], key)
    with st.chat_message("assistant"), st.container(key=f"answer-{key}"):
        if turn.get("error"):
            st.error(_plain(turn["error"]), icon=":material/error:")
        elif turn["mode"] == "compare":
            _render_comparison(turn["result"], key)
        else:
            _render_answer(turn["result"], key)


# Explain how to add the missing key locally or on Streamlit Community Cloud.
def _render_key_setup() -> None:
    with st.container(key="setup"):
        st.markdown("#### Add your Gemini API key")
        st.markdown(
            "The app needs `OPENAI_API_KEY` to search and answer. The key stays on the server "
            "and is never sent to the browser."
        )
        # streamlit_app.py supplies this when secrets exist but the key cannot be read.
        if problem := globals().get("secrets_problem"):
            st.error(problem, icon=":material/error:")
        local, variable, cloud = st.tabs(["Local file", "Environment variable", "Streamlit Cloud"])
        with local:
            st.markdown("Create `.streamlit/secrets.toml` in the project folder, then reload this page.")
            st.code('OPENAI_API_KEY = "your-gemini-api-key"', language="toml")
            st.caption("Git ignores this file, so the key is not committed.")
        with variable:
            st.markdown("Stop the app, set the variable in the same terminal, then start it again.")
            st.caption("Windows PowerShell")
            st.code('$env:OPENAI_API_KEY = "your-gemini-api-key"\nstreamlit run streamlit_app.py', language="powershell")
            st.caption("macOS or Linux")
            st.code('export OPENAI_API_KEY="your-gemini-api-key"\nstreamlit run streamlit_app.py', language="bash")
        with cloud:
            st.markdown("Open **Manage app > Settings > Secrets**, paste this line, and save.")
            st.code('OPENAI_API_KEY = "your-gemini-api-key"', language="toml")
            st.caption("Keep it at the top level, not under a [section].")


# Explain how to bring the separate API back when the dashboard cannot reach it.
def _render_api_setup() -> None:
    with st.container(key="setup"):
        st.markdown("#### Start the RAG API")
        st.markdown(f"Nothing is responding at `{api_url}`. Start the API, then reload this page.")
        st.code("python -m uvicorn rag_pipeline.api:app", language="bash")
        st.caption("If the API runs elsewhere, set STREAMLIT_API_URL to its address.")


# Collect status, settings, and the document inventory in the sidebar.
api_key = ""
ready = bool(os.getenv("OPENAI_API_KEY")) if embedded else _api_online(api_url)
with st.sidebar:
    with st.container(key="side-status"):
        _section("Status")
        if ready:
            st.badge(
                "Ready" if embedded else "API online", color="green", icon=":material/check_circle:"
            )
        else:
            st.badge(
                "Setup needed" if embedded else "API offline",
                color="orange",
                icon=":material/warning:",
            )
        st.button(
            "New conversation",
            icon=":material/add_comment:",
            on_click=_reset,
            disabled=not st.session_state.turns,
            width="stretch",
        )
    with st.container(key="side-mode"):
        _section("Search mode")
        mode = st.radio(
            "Search mode",
            list(MODES),
            format_func=lambda name: MODES[name][0],
            label_visibility="collapsed",
        )
        st.caption(MODES[mode][1])
    if not embedded:
        with st.container(key="side-connection"):
            _section("Connection")
            # Never send the configured key to the browser; visitors can only override it.
            configured_key = _configured_api_key()
            api_key = (
                st.text_input(
                    "API key",
                    type="password",
                    placeholder="Using the configured key" if configured_key else "Optional",
                    help=f"Sent as X-API-Key to {api_url}.",
                )
                or configured_key
            )
    with st.container(key="side-documents"):
        documents_error = None
        documents_heading = st.empty()
        with st.expander("Browse documents", icon=":material/folder_open:"):
            if st.button(
                "Load list" if st.session_state.documents is None else "Refresh list",
                disabled=not ready,
                width="stretch",
            ):
                try:
                    with st.spinner("Loading documents..."):
                        st.session_state.documents = _documents()
                except RequestFailed as error:
                    documents_error = str(error)
            if documents_error:
                st.error(documents_error, icon=":material/error:")
            elif st.session_state.documents is None:
                st.caption("Loading the list indexes the bundled samples if needed.")
            elif not st.session_state.documents:
                st.caption("No documents are indexed yet.")
            for document in st.session_state.documents or []:
                count = document["chunk_count"]
                passages = f'{count} {"passage" if count == 1 else "passages"}'
                st.markdown(f'{_plain(document["source"])}  \n:small[:gray[{passages}]]')
        with documents_heading:
            loaded = st.session_state.documents
            _section("Indexed documents", None if loaded is None else len(loaded))

with st.container(key="topbar"):
    st.html(
        '<div class="topbar"><span class="topbar-mark" aria-hidden="true">R</span>'
        '<span class="topbar-name">Hybrid RAG Studio</span>'
        f'<span class="topbar-mode">{html.escape(MODES[mode][0])} mode</span></div>'
    )

typed = st.chat_input(
    "Ask a question about your documents" if ready else "Finish setup to ask a question",
    max_chars=4000,
    disabled=not ready,
)
question = (typed or st.session_state.pending or "").strip()
st.session_state.pending = None

if not st.session_state.turns and not question:
    st.html(
        '<div class="hero"><h1>Ask your documentation</h1><p>Every answer is drawn from your '
        "indexed documents, with its sources and a check on each citation.</p></div>"
    )
if not ready:
    if embedded:
        _render_key_setup()
    else:
        _render_api_setup()
elif not st.session_state.turns and not question:
    _section("Try a question")
    with st.container(key="prompts"):
        for start in range(0, len(SUGGESTIONS), 2):
            for column, (suggestion, icon) in zip(
                st.columns(2), SUGGESTIONS[start : start + 2], strict=True
            ):
                column.button(
                    suggestion, icon=icon, on_click=_queue, args=(suggestion,), width="stretch"
                )

for index, saved_turn in enumerate(st.session_state.turns):
    _render_turn(saved_turn, str(index))

if question:
    turn = {"question": question, "mode": mode}
    _render_question(question, "pending")
    with st.chat_message("assistant"), st.container(key="answer-pending"):
        with st.spinner("Searching documents and checking citations..."):
            try:
                turn["result"] = _ask(question, mode)
                if st.session_state.documents is None:
                    st.session_state.documents = _documents()
            except RequestFailed as error:
                # A failed document count must not replace an answer that already arrived.
                if "result" not in turn:
                    turn["error"] = str(error)
    st.session_state.turns.append(turn)
    # Rerun so the finished turn and the sidebar render from saved state.
    st.rerun()
