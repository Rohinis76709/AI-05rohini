# streamlit_app.py: Streamlit Community Cloud entrypoint that runs the dashboard without the API

import os
from pathlib import Path
import re
import runpy
import sys

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

ROOT = Path(__file__).resolve().parent
SRC = str(ROOT / "src")

# The package lives in src/ and is not pip-installed on Streamlit Cloud.
if SRC not in sys.path:
    sys.path.insert(0, SRC)


# Copy the key from st.secrets to the environment, which Settings reads. Return why it is missing.
def _load_api_key() -> str | None:
    name = "OPENAI_API_KEY"
    problem = None
    try:
        secrets = st.secrets.to_dict()
    except StreamlitSecretNotFoundError as error:
        secrets = {}
        # Only an unreadable file has a cause. Report its line, never its contents.
        if error.__cause__ is not None:
            line = re.search(r"line \d+", str(error.__cause__))
            problem = (
                f"The Streamlit secrets are not valid TOML{f' ({line[0]})' if line else ''}. "
                "Check that the key is inside straight double quotes, as shown below."
            )
    # Also accept a key pasted below a [section] header, which Streamlit does not export.
    for group in (secrets, *(value for value in secrets.values() if isinstance(value, dict))):
        key = str(group.get(name) or "").strip()
        if key:
            os.environ[name] = key
            return None
    if os.getenv(name, "").strip():
        return None
    if secrets:
        problem = f"Streamlit secrets were found, but `{name}` is missing or empty."
    return problem


secrets_problem = _load_api_key()

# Answer questions in this process unless a separately hosted API is configured.
if not os.getenv("STREAMLIT_API_URL"):
    os.environ.setdefault("RAG_EMBEDDED", "true")
    os.environ.setdefault("RERANKER_ENABLED", "false")

# Run the dashboard as a script so that Streamlit re-executes it on every interaction.
runpy.run_path(
    str(ROOT / "src" / "rag_pipeline" / "ui.py"),
    init_globals={"secrets_problem": secrets_problem},
    run_name="__main__",
)
