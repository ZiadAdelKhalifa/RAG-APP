# RAG-APP — `mongodb-qdrant-rag-v1`

FastAPI RAG pipeline using **MongoDB** for metadata/chunks and **local Qdrant** (file-backed) for vector search.

> **Latest production branch:** switch to `main` or `feat/hybrid-search-eval` for PostgreSQL + pgvector Hybrid Search, Reranking, Async concurrency, Langfuse Cloud tracing, and Ragas evaluation.

## Setup & Run

1. Copy environment templates (never commit real `.env` files):
   - `docker/.env.example` → `docker/.env`
   - `src/.env.example` → `src/.env` (fill in your API key and matching MongoDB password)
2. Start MongoDB container:
   ```bash
   docker compose -f docker/docker-compose.yml up -d
   ```
3. Install dependencies and start the API:
   ```bash
   pip install -r src/requirements.txt
   cd src
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

## Retrieval Modes on This Branch

- **Vector search only (local Qdrant):**
  - `POST http://localhost:8000/api/v1/nlp/index/search/{project_id}`
  - `POST http://localhost:8000/api/v1/nlp/index/answer/{project_id}`
  ```json
  { "text": "your question", "limit": 5 }
  ```
- Hybrid search and reranking are **not** available on this branch — use `main` / `feat/hybrid-search-eval`.
