# RAG-APP — `rag_answer_with_local_ollama`

FastAPI RAG pipeline using **MongoDB**, **local Qdrant**, and a **local Ollama generation model (`qwen3:8`)** via custom `base_url` in `OpenAIProvider`.

> **Latest production branch:** switch to `main` or `feat/hybrid-search-eval` for PostgreSQL + pgvector Hybrid Search, Reranking, Async concurrency, Langfuse Cloud tracing, and Ragas evaluation.

## Setup & Run

1. Copy `.env.example` → `.env` (never commit real `.env` files).
2. Pull and run the local Ollama model:
   ```bash
   ollama pull qwen3:8
   ollama serve
   ```
3. Start MongoDB:
   ```bash
   docker compose -f docker/docker-compose.yml up -d
   ```
4. Install dependencies and start the API:
   ```bash
   pip install -r src/requirements.txt
   cd src
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

## Retrieval Modes on This Branch

- **Vector search only (local Qdrant) + local Ollama (`qwen3:8`) generation:**
  - `POST http://localhost:8000/api/v1/nlp/index/search/{project_id}`
  - `POST http://localhost:8000/api/v1/nlp/index/answer/{project_id}`
  ```json
  { "text": "your question", "limit": 5 }
  ```
- Hybrid search and reranking are **not** available on this branch — use `main` / `feat/hybrid-search-eval`.
