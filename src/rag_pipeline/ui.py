# ui.py: provides the Streamlit chat dashboard for asking questions and inspecting evidence

import logging
import os
import re

import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from rag_pipeline.errors import describe_error
from rag_pipeline.models import AskRequest, new_thread_id

MODES = {
    "hybrid": "Hybrid",
    "dense": "Semantic only",
    "sparse": "Keyword only",
    "compare": "Compare hybrid and semantic",
}
MODE_HELP = (
    "**Hybrid** combines meaning and keyword search. **Semantic only** matches meaning. "
    "**Keyword only** matches exact terms, such as error codes. **Compare** answers twice, "
    "using about twice the model calls."
)
SUGGESTIONS = (
    "How do we escalate a SEV1 incident?",
    "What should I do about error SEARCH-429?",
    "When are production releases scheduled?",
)

st.set_page_config(
    page_title="Hybrid RAG Studio", page_icon=":material/library_books:", layout="centered"
)
# Adjust only spacing that the theme cannot express, including tighter padding on phones.
st.html(
    """<style>
    .stMainBlockContainer { padding-top: 3.5rem; }
    .stMainBlockContainer h1 { font-size: 2.25rem; }
    [data-testid="stMetricValue"] { font-size: 1.5rem; }
    @media (max-width: 640px) {
        .stMainBlockContainer { padding: 3.5rem 1rem 1rem; }
        .stMainBlockContainer h1 { font-size: 1.75rem; }
    }
    </style>"""
)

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
    from rag_pipeline.config import Settings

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
def _render_evidence(chunks: list[dict]) -> None:
    for item in chunks:
        chunk = item["chunk"]
        location = [chunk["source"], chunk.get("section_heading")]
        if chunk.get("page_number"):
            location.append(f'page {chunk["page_number"]}')
        scores = {
            "Semantic": item["dense_score"],
            "Keyword": item["bm25_score"],
            "Fusion": item["rrf_score"],
            "Rerank": item["rerank_score"],
        }
        with st.container(border=True):
            title = " · ".join(_plain(part) for part in location if part)
            st.markdown(f':violet-badge[{item["rank"]}] **{title}**')
            st.markdown(_plain(chunk["text"]))
            st.caption(
                " · ".join(f"{name} {score:.3f}" for name, score in scores.items() if score is not None)
            )


# Show whether each claim is supported by the passage it cites.
def _render_checks(citations: list[dict]) -> None:
    for citation in citations:
        icon = ":green[:material/check_circle:]" if citation["verified"] else ":red[:material/cancel:]"
        status = "Supported" if citation["verified"] else "Not supported"
        source = f' · {citation["source"]}' if citation["source"] else ""
        st.markdown(f'{icon} **{status}**{source}  \n{_plain(citation["claim"])}')
        st.caption(_plain(citation["rationale"]))


# Render one answer first, then its confidence, evidence, and verification details.
def _render_answer(result: dict) -> None:
    if result["insufficient_context"]:
        st.warning(_plain(result["answer"]), icon=":material/search_off:")
    else:
        st.markdown(re.sub(r"\[(\d+)\]", r":violet-badge[\1]", _plain(result["answer"])))
    _confidence_badge(result["confidence"])
    chunks, citations = result["retrieved_chunks"], result["citations"]
    if chunks:
        with st.expander(f"Sources ({len(chunks)})", icon=":material/description:"):
            _render_evidence(chunks)
    if citations:
        supported = sum(item["verified"] for item in citations)
        with st.expander(
            f"Citation checks ({supported} of {len(citations)} supported)",
            icon=":material/fact_check:",
        ):
            _render_checks(citations)
    with st.expander("Confidence details", icon=":material/analytics:"):
        breakdown = result["confidence_breakdown"]
        with st.container(horizontal=True):
            st.metric("Retrieval", f'{breakdown["retrieval_confidence"]:.0%}', border=True)
            st.metric("Citations", f'{breakdown["citation_coverage"]:.0%}', border=True)
            st.metric("Completeness", f'{breakdown["answer_completeness"]:.0%}', border=True)


# Render one saved exchange; comparisons use tabs so they stay readable on phones.
def _render_turn(turn: dict) -> None:
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(_plain(turn["question"]))
    with st.chat_message("assistant", avatar=":material/library_books:"):
        if turn.get("error"):
            st.error(_plain(turn["error"]), icon=":material/error:")
        elif turn["mode"] == "compare":
            hybrid, dense = st.tabs(["Hybrid", "Semantic only"])
            with hybrid:
                _render_answer(turn["result"]["hybrid"])
            with dense:
                _render_answer(turn["result"]["dense"])
        else:
            _render_answer(turn["result"])


# Collect settings, connection status, and the document inventory in the sidebar.
api_key = ""
with st.sidebar:
    st.subheader("Hybrid RAG Studio")
    ready = bool(os.getenv("OPENAI_API_KEY")) if embedded else _api_online(api_url)
    if ready:
        st.badge("Ready" if embedded else "API online", color="green", icon=":material/check_circle:")
    else:
        st.badge(
            "Setup needed" if embedded else "API offline", color="orange", icon=":material/warning:"
        )
    st.button(
        "New conversation",
        icon=":material/add_comment:",
        on_click=_reset,
        disabled=not st.session_state.turns,
        width="stretch",
    )
    mode = st.selectbox("Search mode", list(MODES), format_func=MODES.get, help=MODE_HELP)
    if not embedded:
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
    st.divider()
    st.markdown("**Documents**")
    if st.button(
        "Show indexed documents",
        icon=":material/folder_open:",
        disabled=not ready,
        width="stretch",
    ):
        try:
            with st.spinner("Loading documents..."):
                st.session_state.documents = _documents()
        except RequestFailed as error:
            st.session_state.documents = None
            st.error(str(error), icon=":material/error:")
    if st.session_state.documents == []:
        st.info("No documents are indexed yet.")
    for document in st.session_state.documents or []:
        count = document["chunk_count"]
        passages = f'{count} {"passage" if count == 1 else "passages"}'
        st.markdown(f':material/description: {_plain(document["source"])}  \n:small[:gray[{passages}]]')

st.title("Ask your documentation")
st.caption("Answers come from your indexed documents, with sources and citation checks.")

if not ready and embedded:
    st.warning(
        "**An OpenAI API key is needed.** Add `OPENAI_API_KEY` to the app's secrets. "
        "On Streamlit Community Cloud, open **Settings > Secrets**.",
        icon=":material/key:",
    )
elif not ready:
    st.warning(
        f"**The RAG API is not responding** at `{api_url}`. Start it, then reload this page.",
        icon=":material/cloud_off:",
    )

typed = st.chat_input(
    "Ask a question about your documents" if ready else "Unavailable until setup is complete",
    max_chars=4000,
    disabled=not ready,
)
question = (typed or st.session_state.pending or "").strip()
st.session_state.pending = None

if not st.session_state.turns and not question:
    with st.container(border=True):
        st.markdown("**Try a question**")
        for index, suggestion in enumerate(SUGGESTIONS):
            st.button(
                suggestion,
                key=f"suggestion-{index}",
                on_click=_queue,
                args=(suggestion,),
                disabled=not ready,
                width="stretch",
            )

for saved_turn in st.session_state.turns:
    _render_turn(saved_turn)

if question:
    turn = {"question": question, "mode": mode}
    progress = st.empty()
    with progress.container():
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(_plain(question))
        with st.chat_message("assistant", avatar=":material/library_books:"):
            with st.spinner("Searching documents and checking citations..."):
                try:
                    turn["result"] = _ask(question, mode)
                except RequestFailed as error:
                    turn["error"] = str(error)
    st.session_state.turns.append(turn)
    # Rerun so the finished turn and the sidebar buttons render from saved state.
    st.rerun()
