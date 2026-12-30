# RAG-APP — `saving-embeddings-using-PGvector`

FastAPI RAG pipeline storing both metadata/chunks and **vector embeddings** inside **PostgreSQL + pgvector** (HNSW index), with optional fallback to local Qdrant.

> **Latest production branch:** switch to `main` or `feat/hybrid-search-eval` for Hybrid Search (RRF + Arabic FTS), Reranking, Async concurrency, Langfuse Cloud tracing, and Ragas evaluation.

## Setup & Run

1. Copy environment templates (never commit real `.env` files):
   - `docker/.env.example` → `docker/.env`
   - `src/.env.example` → `src/.env` (fill in your API key and matching Postgres password)
2. Start PostgreSQL (`pgvector`) container:
   ```bash
   docker compose -f docker/docker-compose.yml up -d pgvector
   ```
3. Run Alembic migrations:
   ```bash
   cd src/models/db_schemes/minirag
   alembic upgrade head
   ```
4. Start the API:
   ```bash
   cd src
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

## Retrieval Modes on This Branch

- **Vector search only (`PGVECTOR` or `QDRANT` via `VECTOR_DB_BACKEND`):**
  - `POST http://localhost:8000/api/v1/nlp/index/search/{project_id}`
  - `POST http://localhost:8000/api/v1/nlp/index/answer/{project_id}`
  ```json
  { "text": "your question", "limit": 5 }
  ```
- Hybrid search and reranking are **not** available on this branch — use `main` / `feat/hybrid-search-eval`.
