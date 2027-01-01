# Arabic/English Hybrid RAG System

Production-oriented Arabic & English **Retrieval-Augmented Generation (RAG)** API built with **FastAPI (async)**, **PostgreSQL (`pgvector` HNSW + Arabic/simple GIN FTS)**, **Weighted RRF**, **Cross-Encoder Reranking**, **Redis Lua Distributed Rate Limiting**, **Security Guardrails**, **Langfuse Cloud Tracing**, **Prometheus + Grafana**, **GitHub Actions CI**, and a **TyDi QA Arabic + Ragas** evaluation harness.

> **Primary branch:** `main`. Supporting Arabic engineering report (9-page PDF): [`docs/feat-hybrid-search-eval-report.pdf`](docs/feat-hybrid-search-eval-report.pdf)

---

## Architecture & Request Flow

```text
Client -> Nginx (sets X-Real-IP from $remote_addr; restricts /metrics to internal CIDRs)
  │
  ▼
FastAPI Security Middleware (X-API-Key constant-time auth + Redis Lua rate limiter)
  │
  ▼
Unified Guardrails (BOTH /search and /answer)
  ├── Direct AR/EN Prompt-Injection Check (blocks BEFORE embedding/DB/LLM)
  ├── Retrieval: Vector (pgvector HNSW) + Keyword (PostgreSQL GIN FTS: normalization,
  │              ال-prefix expansion, stopword filtering, OR to_tsquery)
  │              -> Weighted RRF (0.80 / 0.20, k=10) -> Top 20 Candidates
  ├── Optional Reranker: cohere/rerank-5-fast (pooled httpx.AsyncClient + backoff) -> Top k
  │              (returns actual `reranked` outcome, not requested setting)
  ├── Calibrated Rerank Score Gate (/answer only, RERANK_MIN_SCORE=0.15 when reranked=true)
  └── Indirect-Injection Chunk Drop + PII/Secret Redaction (query, chunks, answer)
  │
  ▼
/answer Generator: openai/gpt-4.1-mini (AsyncOpenAI, Arabic few-shot) -> Output Leak Guard
  └── Response omits full_prompt/chat_history; returns sanitized `contexts` for auditing/eval

Observability: Langfuse Cloud (langfuse==4.18.0) + Prometheus (/metrics, route-template labels)
```

| Role | Model ID (via OpenRouter) | Price (per 1M tokens) | Purpose |
| --- | --- | --- | --- |
| Embedding | `openai/text-embedding-3-small` | `$0.02` | Indexing + query vectors |
| Reranking | `cohere/rerank-5-fast` | `$0.02` | Optional top-20 cross-encoder reranking |
| Generation | `openai/gpt-4.1-mini` | `$0.40 in / $1.60 out` | Concise 1-sentence Arabic/English RAG answer |

---

## Security Guardrails & Distributed Rate Limiting

Every request to `/api/v1/data/*` and `/api/v1/nlp/*` passes through deterministic checks:

| Layer | Behavior | Metric Event (`guardrail_events_total`) |
| --- | --- | --- |
| API Key Auth (`X-API-Key`) | Constant-time `hmac.compare_digest` vs. self-generated `APP_API_KEY` (disabled when empty in local dev) | `auth_failed` (`HTTP 401`) |
| Distributed Rate Limiter | Atomic Lua sliding window on `redis:8.0.3-alpine` (`REDIS_URL`), SHA-256 hashed keys, uses Nginx `X-Real-IP` (ignores spoofable `X-Forwarded-For`), falls back to in-memory if Redis drops | `rate_limited` (`HTTP 429` + `Retry-After`) |
| Prompt Injection (`/search` & `/answer`) | Normalizes diacritics/hamza/whitespace and blocks AR/EN attacks **before** embedding, DB, or LLM (`/search` returns `HTTP 400`, `/answer` returns safe refusal) | `prompt_injection` |
| Confidence Gate (`/answer`) | When `reranked=true`, skips the LLM if top calibrated rerank score `< RERANK_MIN_SCORE` (`0.15`) | `low_confidence` |
| Indirect Injection & PII Masking (`/search` & `/answer`) | Drops poisoned chunks and masks secrets → emails → 14-digit Egyptian national IDs → payment cards → phones (preserves years, percentages, gene names like `BRCA1`) | `indirect_injection`, `pii_redacted` |
| Output Leak Guard (`/answer`) | Blocks answers echoing `>= 32` normalized characters of the system prompt | `output_leak` |
| Safe Response Shape (`/answer`) | Omits `full_prompt` and `chat_history`; returns sanitized `contexts` and actual `reranked` boolean | — |
| Internal Metrics (`/metrics`) | Standard `/metrics` restricted in `docker/nginx/default.conf` to `127.0.0.1` and RFC1918 Docker CIDRs; Prometheus labels use FastAPI route templates (`{project_id}`) to prevent cardinality explosion | — |

Environment variables (`docker/env/.env.example.app` + `docker/env/.env.example.redis`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `SECURITY_GUARDRAILS_ENABLED` | `true` | Toggle injection, PII, confidence gate, and leak checks |
| `APP_API_KEY` | *(empty)* | Self-generated key (`python -c "import secrets; print(secrets.token_urlsafe(32))"`) |
| `RATE_LIMIT_ENABLED` | `true` | Enable per-key / per-`X-Real-IP` sliding-window limiter |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | `60` | Max requests per 60-second window |
| `REDIS_URL` | *(empty)* | `redis://:<password>@redis:6379/0` (enables distributed Redis limiter) |
| `RERANK_MIN_SCORE` | `0.15` | Minimum calibrated rerank score to call the LLM |

> **Deployment note:** Do not expose FastAPI port `8000` directly to untrusted clients in production; route traffic through Nginx so `X-Real-IP` is overwritten from `$remote_addr` and `/metrics` stays internal.

---

## Benchmarks & Evaluation

> **Methodology note:** The historical tables below were collected prior to the boundary-regex matching update and unified `eval/evaluate.py` schema (`--rerank`/`--no-rerank`, single-call `/answer` `contexts`, `nDCG@k`, `p50/p95`, `n_valid`, `.per_item.csv`, and `seed=42` dev/test split). Re-run the reproducible commands below with Docker running to regenerate held-out single-variable ablation artifacts in the unified schema.

### 1. Retrieval Benchmark (Historical — TyDi QA Arabic, 921 Qs, `project_id=777`)

| Mode | Hit@1 | Hit@5 | MRR@5 | Avg DB Latency |
| --- | --- | --- | --- | --- |
| `keyword` (GIN FTS, `arabic \|\| simple`) | 51.68% | 77.52% | 0.6169 | 22.96 ms |
| `vector` (`text-embedding-3-small` + HNSW) | 80.46% | 92.07% | 0.8528 | 8.46 ms |
| `hybrid` (naive RRF `50/50`, `k=60`) | 73.72% | 91.64% | 0.8100 | 26.23 ms |
| **`hybrid` (tuned RRF `0.80/0.20`, `k=10`)** | **80.67%** | **92.62%** | **0.8584** | **29.54 ms** |

Held-out 461-Q split: `MRR@5` `0.8467` (`vector`) → `0.8519` (`hybrid`).

### 2. Reranker A/B (Historical — 50-item sample, `cohere/rerank-5-fast`)

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg Latency |
| --- | --- | --- | --- | --- | --- |
| `hybrid` (`rerank=false`) | 82.00% | 96.00% | 96.00% | 0.8833 | 630.7 ms |
| **`hybrid + rerank`** | **98.00%** | **98.00%** | **98.00%** | **0.9800** | **2,454.9 ms** |

### 3. Generation Model & Prompt Comparison (Historical — separate from retrieval)

| Stage | Config | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Errors |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Baseline | `k=5 \| gpt-4o-mini \| en` | `0.9184` | `0.6462` | `0.9152` | `0.9600` | `6 / 200` |
| 2. Prompt Fix | `k=5 \| gpt-4o-mini \| concise` | `0.9062` | `0.7134` | `0.8595` | `0.9800` | `25 / 200` |
| 3. Rerank + Model | `k=3 \| rerank \| gpt-4.1-mini \| ar` | `0.9400` | `0.7456` | `0.9767` | `1.0000` | `0 / 200` |
| 4. Async + Retries | `async \| pool \| retry \| k=3 \| gpt-4.1-mini` | `0.9420` | `0.7353` | `0.9746` | `1.0000` | `6 / 200` |

Saved historical artifacts: `eval/ragas_results.json`, `eval/ragas_results_after_prompt_fix.json`, `eval/ragas_results_final_rerank.json`, `eval/ragas_results_async.json`. Note: OpenRouter returned `n=1` instead of `n=3` for `answer_relevancy`.

### 4. Live Concurrency A/B & Langfuse Trace Breakdown

| Version (5 concurrent `/answer/777` calls) | Wall Time | Per Request | Errors |
| --- | --- | --- | --- |
| Before (sync clients) | `44.16 s` | `38.01 s – 44.16 s` | `0 / 5` |
| **After (`AsyncOpenAI` + pooled `httpx.AsyncClient`)** | **`3.85 s`** | **`3.12 s – 3.84 s`** | **`0 / 5`** |

Langfuse Cloud (`langfuse==4.18.0`) single-trace retrieval breakdown: `rag-search` `1.86 s` (`embedding` `969 ms` + `reranking` `819 ms` + **`PostgreSQL Hybrid SQL` `29.5 ms`**).

---

## Reproducible Clean Ablation (`seed=42`)

```bash
# 1. Held-out retrieval ablation: vector vs hybrid (no rerank)
python eval/evaluate.py --base-url http://localhost --project-id 777 \
  --dataset eval/tydiqa_ar_golden.json --split test --seed 42 --dev-size 200 --test-size 200 \
  --modes vector keyword hybrid --no-rerank --k 5 --output eval/ablation_retrieval_k5.json

# 2. Isolated reranker ablation at fixed k=3 (same split, same mode)
python eval/evaluate.py --base-url http://localhost --project-id 777 \
  --dataset eval/tydiqa_ar_golden.json --split test --seed 42 --dev-size 200 --test-size 200 \
  --modes hybrid --no-rerank --k 3 --output eval/ablation_hybrid_k3_norerank.json

python eval/evaluate.py --base-url http://localhost --project-id 777 \
  --dataset eval/tydiqa_ar_golden.json --split test --seed 42 --dev-size 200 --test-size 200 \
  --modes hybrid --rerank --k 3 --output eval/ablation_hybrid_k3_rerank.json

# 3. Single-call /answer + Ragas (writes *.per_item.csv with n_valid counts)
.venv-eval/bin/python eval/evaluate.py --base-url http://localhost --project-id 777 \
  --dataset eval/tydiqa_ar_golden.json --split test --seed 42 --limit 50 \
  --modes hybrid --rerank --k 3 --with-ragas --output eval/ablation_ragas_k3_rerank.json
```

---

## Quick Start (Docker Compose)

1. Copy env templates under `docker/env/`:
   - `.env.example.app` → `.env.app`
   - `.env.example.postgres` → `.env.postgres`
   - `.env.example.redis` → `.env.redis` (set matching `REDIS_URL` in `.env.app`)
   - `.env.example.grafana` → `.env.grafana`
   - `.env.example.postgres-exporter` → `.env.postgres-exporter`
   - *(Optional)* Add `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` for Langfuse Cloud.
2. Start the stack:
   ```bash
   docker compose -f docker/docker-compose.yml up -d --build
   ```
3. Endpoints:
   - API via Nginx: `http://localhost/api/v1/` | Swagger (local dev): `http://localhost:8000/docs`
   - Prometheus: `http://localhost:9090` | Grafana: `http://localhost:3000`
   - Redis: `localhost:6379` | PostgreSQL: `localhost:5400` | Qdrant: `http://localhost:6333`

API modes on `POST /api/v1/nlp/index/answer/{project_id}` (or `/search/{project_id}`):
- Best accuracy: `{"text": "ما عاصمة جورجيا؟", "limit": 3, "mode": "hybrid", "rerank": true}`
- Fast hybrid: `{"text": "...", "limit": 5, "mode": "hybrid", "rerank": false}`
- Vector only: `{"text": "...", "limit": 5, "mode": "vector", "rerank": false}`
- Keyword only (zero embedding cost): `{"text": "BRCA1", "limit": 5, "mode": "keyword", "rerank": false}`

---

## Tests & Smoke Verification

```bash
# Lint + unit/security/eval tests (matches GitHub Actions CI)
pip install -r src/requirements.txt pytest ruff
ruff check --select E9,F63,F7,F82 src eval tests
pytest -q tests/

# Live security smoke test against running stack
python eval/security_smoke.py --base-url http://localhost --project-id 777 --api-key YOUR_APP_API_KEY
```

---

## Repository Branches

| Branch | Stack |
| --- | --- |
| `main` | FastAPI (async) + PostgreSQL/pgvector Hybrid + Rerank + Security Guardrails + Redis Rate Limiter + Langfuse + Prometheus/Grafana + CI |
| `celery-app` | Earlier async ingestion variant with Celery + RabbitMQ + Redis + Flower |
| `deploying-level` | Pre-hybrid Docker + Prometheus/Grafana baseline |
| `saving-embeddings-using-PGvector` / `postgres_branch` / `rag_answer_with_local_ollama` / `mongodb-qdrant-rag-v1` | Earlier storage/model iterations |

Gitignored local artifacts: `eval/tydiqa_ar_corpus.txt`, `eval/tydiqa_ar_passages.json`, `eval/last_results.json`, `.venv-eval/`, and all real `.env*` files.
