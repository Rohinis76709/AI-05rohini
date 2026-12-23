# AI-05 Hybrid RAG Studio: Deployment Handover

**Status:** Live on Streamlit Community Cloud. The owner reported on 2026-12-23 that all 7 live checks passed on the redesigned dashboard.

| Item | Value |
|---|---|
| App URL | _To be added_ |
| Repository | [Rohinis76709/AI-05rohini](https://github.com/Rohinis76709/AI-05rohini) |
| Branch | `main` |
| Main file path | `streamlit_app.py` |
| Python version | 3.12 (recommended; confirm in the app's settings) |
| Dependencies | `requirements.txt` (pinned versions) |
| Final code commit | `c4e8f0730462e815379b169f3a1c186958b812a4` (later commits only update this note) |

## Secrets

Set these in the app's **Settings > Secrets**, never in Git.

- **Required:** `OPENAI_API_KEY`
- **Optional:** `STREAMLIT_API_URL` and `api_key`, only when using a separately hosted FastAPI server

## How it runs

- The search and answering service runs inside the Streamlit app, so no separate API server is needed.
- The default models are `gpt-4o-mini` for answers and `text-embedding-3-small` for search.
- Pushing to `main` updates the live app automatically.

## Testing

All 43 automated tests pass on Python 3.12 and 3.14.

## Known limits

- **Cost:** every question uses the owner's OpenAI credit, so keep a spending limit set.
- **Temporary storage:** the index is rebuilt after a restart, so the first question is slower.
- **Adding documents:** there is no upload button. Add files to `data/sample_docs`, push, and reboot the app.
- **Reranker:** this optional step is off on Community Cloud because it needs very large packages.
- **Upgrades:** LangGraph warns that a future version will change how chat history is stored. Test before raising its pinned version.
