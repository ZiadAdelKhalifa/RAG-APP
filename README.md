# RAG-APP — `celery-app`

Asynchronous background processing branch adding **Celery**, **RabbitMQ**, **Redis**, **Flower**, task idempotency (`IdempotencyManager`), and scheduled cleanup (`celery-beat`) on top of **FastAPI + PostgreSQL + pgvector**.

> **Latest search/eval branch:** switch to `main` or `feat/hybrid-search-eval` for Hybrid Search (RRF + Arabic FTS), Reranking, Async concurrency, Langfuse Cloud tracing, and Ragas evaluation.

## Setup & Run

1. Copy all environment templates under `docker/env/` (never commit real `.env` files):
   - `.env.example.app` → `.env.app`
   - `.env.example.postgres` → `.env.postgres`
   - `.env.example.grafana` → `.env.grafana`
   - `.env.example.postgres-exporter` → `.env.postgres-exporter`
   - `.env.example.rabbitmq` → `.env.rabbitmq`
   - `.env.example.redis` → `.env.redis`
2. Start the full stack:
   ```bash
   docker compose -f docker/docker-compose.yml up -d --build
   ```
3. Service URLs:
   - FastAPI: `http://localhost:8000` | Nginx: `http://localhost`
   - Flower (Celery monitor): `http://localhost:5555` | RabbitMQ UI: `http://localhost:15672`
   - Prometheus: `http://localhost:9090` | Grafana: `http://localhost:3000`

## Retrieval & Workflow Modes on This Branch

- **Background processing chain (`process_and_push_workflow`):** chunks and indexes uploaded files asynchronously via RabbitMQ/Celery workers.
- **Vector search only (`PGVECTOR`):**
  - `POST http://localhost/api/v1/nlp/index/search/{project_id}`
  - `POST http://localhost/api/v1/nlp/index/answer/{project_id}`
  ```json
  { "text": "your question", "limit": 5 }
  ```
- Hybrid search and reranking are **not** available on this branch — use `main` / `feat/hybrid-search-eval`.
