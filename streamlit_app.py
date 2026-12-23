# streamlit_app.py: Streamlit Community Cloud entrypoint that runs the dashboard without the API

import os
from pathlib import Path
import runpy
import sys

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

ROOT = Path(__file__).resolve().parent
SRC = str(ROOT / "src")

# The package lives in src/ and is not pip-installed on Streamlit Cloud.
if SRC not in sys.path:
    sys.path.insert(0, SRC)

# Reading secrets exports root-level values as environment variables, which Settings reads.
try:
    st.secrets.to_dict()
except StreamlitSecretNotFoundError:
    pass

# Answer questions in this process unless a separately hosted API is configured.
if not os.getenv("STREAMLIT_API_URL"):
    os.environ.setdefault("RAG_EMBEDDED", "true")
    os.environ.setdefault("RERANKER_ENABLED", "false")

# Run the dashboard as a script so that Streamlit re-executes it on every interaction.
runpy.run_path(str(ROOT / "src" / "rag_pipeline" / "ui.py"), run_name="__main__")
