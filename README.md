# SmartCache

Semantic cache for LLM apps. Similar questions reuse an earlier answer instead of calling the LLM again.

Stack: Python, FastAPI, Sentence Transformers (all-MiniLM-L6-v2), FAISS, SQLite, Gemini API, Streamlit, Plotly.

## Run locally

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
```

Put your Gemini key in `.env` (GEMINI_API_KEY=...), or set MOCK_LLM=true to try it with no key.

Terminal 1 (backend): `uvicorn app.main:app --reload`
Terminal 2 (chat UI): `streamlit run dashboard/app.py`

API docs: http://localhost:8000/docs . Tests: `python -m pytest`

## How a request flows

query -> validate -> embed -> FAISS search -> hit if similarity >= threshold AND not expired AND same
model/prompt version AND same namespace -> return stored answer, else call LLM, store, return.

SQLite holds query, response, embedding, metadata and the request log. FAISS holds vectors only and is
rebuilt from SQLite on startup. Queries with words like "today" or "latest" skip the cache.

## Known limitations

Each message is standalone (no conversation context). The time-sensitive rule is keyword based.
The similarity threshold (default 0.85) must be tuned with your own labelled question pairs.
