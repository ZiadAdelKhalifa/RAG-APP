# RAG-APP — `deploying-level`

Production deployment stack with **8 Docker services**: **FastAPI**, **Nginx**, **PostgreSQL + pgvector**, **Qdrant**, **Prometheus**, **Grafana**, **node-exporter**, and **postgres-exporter**, plus automatic Alembic migrations on startup.

> **Latest branch:** switch to `main` or `feat/hybrid-search-eval` for Hybrid Search (RRF + Arabic FTS), Reranking, Async concurrency, Langfuse Cloud tracing, and Ragas evaluation.

## Setup & Run

1. Copy all environment templates under `docker/env/` (never commit real `.env` files):
   - `.env.example.app` → `.env.app`
   - `.env.example.postgres` → `.env.postgres`
   - `.env.example.grafana` → `.env.grafana`
   - `.env.example.postgres-exporter` → `.env.postgres-exporter`
2. Start all services:
   ```bash
   docker compose -f docker/docker-compose.yml up -d --build
   ```
3. Service URLs:
   - FastAPI: `http://localhost:8000` | Nginx: `http://localhost`
   - Prometheus: `http://localhost:9090` | Grafana: `http://localhost:3000`
   - Qdrant: `http://localhost:6333` | PostgreSQL: `localhost:5400`

## Retrieval Modes on This Branch

- **Vector search only (`PGVECTOR` or `QDRANT`):**
  - `POST http://localhost/api/v1/nlp/index/search/{project_id}`
  - `POST http://localhost/api/v1/nlp/index/answer/{project_id}`
  ```json
  { "text": "your question", "limit": 5 }
  ```
- Hybrid search and reranking are **not** available on this branch — use `main` / `feat/hybrid-search-eval`.
