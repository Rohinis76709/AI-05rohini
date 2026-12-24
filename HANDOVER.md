# AI-05 Hybrid RAG Studio: Deployment Handover

**Status:** Live on Streamlit Community Cloud. The owner confirmed on 2026-12-24, after the switch to Gemini, that the app shows Ready and answers a sample question. The 7 live checks reported on 2026-12-23 were made before the switch and have not all been repeated.

| Item | Value |
|---|---|
| App URL | Available from the owner |
| Repository | [Rohinis76709/AI-05rohini](https://github.com/Rohinis76709/AI-05rohini) |
| Branch | `main` |
| Main file path | `streamlit_app.py` |
| Python version | 3.12 |
| Dependencies | `requirements.txt` (pinned versions) |
| Final code commit | `450448b02b19236d4d7d12eafe9d7539e2fb6c13` (later commits only update this note) |

## Secrets

Set these in the app's **Settings > Secrets**, never in Git.

- **Required:** `OPENAI_API_KEY`, set to a Gemini key inside double quotes
- **Optional:** `STREAMLIT_API_URL` and `api_key`, only when using a separately hosted FastAPI server

## How it runs

- The search and answering service runs inside the Streamlit app, so no separate API server is needed.
- The default models are `gemini-3.5-flash-lite` for answers and `gemini-embedding-2` for search.
- Pushing to `main` updates the live app automatically.

## Testing

All 57 automated tests pass on Python 3.11, 3.12, and 3.14. They run offline and do not call Gemini.

## Known limits

- **Quota:** each answer makes one embedding call and three chat calls, and Compare makes twice that. The free tier limits calls per minute, so heavy use can show a rate-limit message.
- **Privacy:** Google can use free-tier content to improve its products, so do not index confidential documents.
- **Setup needed:** if the app shows this with no red message, its Secrets box is empty. Add the key and reboot the app.
- **Temporary storage:** the index is rebuilt after a restart, so the first question is slower.
- **Adding documents:** there is no upload button. Add files to `data/sample_docs`, push, and reboot the app.
- **Reranker:** this optional step is off on Community Cloud because it needs very large packages.
- **Upgrades:** LangGraph warns that a future version will change how chat history is stored. Test before raising its pinned version.
