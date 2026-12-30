# RAG-APP (`feat/security-guardrails`)

Production-oriented Arabic & English **Retrieval-Augmented Generation (RAG)** API built with **FastAPI**, **PostgreSQL + pgvector**, **native Hybrid Search (Weighted RRF + Arabic/Simple GIN FTS)**, **Cross-Encoder Reranking**, **Async Concurrency + Retries**, **Langfuse Cloud Observability**, **Security Guardrails + Redis Distributed Rate Limiting**, **Prometheus + Grafana**, **GitHub Actions CI**, and a **921-question TyDi QA Arabic + Ragas** evaluation suite.

> Simplified Arabic engineering report (PDF, 9 pages — Pages 1–7 performance + Langfuse, Pages 8–9 standalone security appendix): [`docs/feat-hybrid-search-eval-report.pdf`](docs/feat-hybrid-search-eval-report.pdf)

---

## Architecture & Models

```text
User Query (1..2000 chars)
  ├── Vector Search  (pgvector HNSW cosine)
  └── Keyword Search (PostgreSQL GIN FTS: arabic || simple)
          │
          ▼
   Weighted RRF (0.80 / 0.20, k=10) ──► Top 20 Candidates
          │
          ▼
   Reranker (cohere/rerank-5-fast, optional, httpx.AsyncClient + backoff) ──► Top 3 Chunks
          │
          ▼
   Generator (openai/gpt-4.1-mini, AsyncOpenAI, Arabic few-shot) ──► Concise Answer

Observability: Langfuse Cloud (langfuse==4.18.0) -> rag-answer -> rag-search -> rag-rerank -> LLM/Embedding spans
```

| Role | Model ID (via OpenRouter) | Price (per 1M tokens) | Purpose |
| --- | --- | --- | --- |
| Embedding | `openai/text-embedding-3-small` | `$0.02` | Indexing + query vectors (`<$0.01` for 842 passages / 921 Qs) |
| Reranking | `cohere/rerank-5-fast` | `$0.02` | Reorders top-20 candidates (`~$0.02–$0.04` per 921 Qs) |
| Generation | `openai/gpt-4.1-mini` | `$0.40 in / $1.60 out` | Concise 1-sentence Arabic/English RAG answer |

---

## Evaluation Benchmarks

### 1. Retrieval Benchmark — TyDi QA Arabic (921 Qs, `project_id=777`, 1,175 chunks)

| Mode | Hit@1 | Hit@5 | MRR@5 | Avg DB Latency |
| --- | --- | --- | --- | --- |
| `keyword` (`arabic \|\| simple` + GIN) | 51.68% | 77.52% | 0.6169 | 22.96 ms |
| `vector` (`text-embedding-3-small` + HNSW) | 80.46% | 92.07% | 0.8528 | 8.46 ms |
| `hybrid` (naive RRF `50/50`, `k=60`) | 73.72% | 91.64% | 0.8100 | 26.23 ms |
| **`hybrid` (tuned Weighted RRF `0.80/0.20`, `k=10`)** | **80.67%** | **92.62%** | **0.8584** | **29.54 ms** |

- Held-out 461-question split: `MRR@5` improved from `0.8467` (`vector`) to **`0.8519`** (`hybrid`), `Hit@5` from `92.41%` to **`92.62%`**.

### 2. Reranker A/B Benchmark — `cohere/rerank-5-fast` (50-item sample)

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg Retrieval Latency |
| --- | --- | --- | --- | --- | --- |
| `hybrid` (`rerank=false`) | 82.00% | 96.00% | 96.00% | 0.8833 | 630.7 ms |
| **`hybrid + rerank`** | **98.00%** | **98.00%** | **98.00%** | **0.9800** | **2,454.9 ms** |

### 3. 4-Stage End-to-End Evaluation — Ragas `0.4.4` (same 50-item sample)

| Stage | Configuration | Hit@1 | Search ms | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Timeouts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1. Baseline** | `k=5 \| gpt-4o-mini \| en` | `82.0%` | `741.0` | `0.9184` | `0.6462` | `0.9152` | `0.9600` | `6 / 200` |
| **2. Prompt Fix** | `k=5 \| gpt-4o-mini \| concise` | `82.0%` | `699.7` | `0.9062` | `0.7134` | `0.8595` | `0.9800` | `25 / 200` |
| **3. Rerank** | `k=3 \| rerank \| gpt-4.1-mini \| ar` | `98.0%` | `8,984.2` | `0.9400` | `0.7456` | `0.9767` | `1.0000` | `0 / 200` |
| **4. Async + Retries** | **`async \| pool \| retry \| k=3 \| gpt-4.1-mini`** | **`98.0%`** | **`1,355.6`** | **`0.9420`** | **`0.7353`** | **`0.9746`** | **`1.0000`** | **`6 / 200`** |
| **Total Gain (1 → 4)** | — | **`+16.0 pp`** | — | **`+0.0236`** | **`+0.0891`** | **`+0.0594`** | **`+0.0400`** | — |

> Saved artifacts: `eval/ragas_results.json`, `eval/ragas_results_after_prompt_fix.json`, `eval/ragas_results_final_rerank.json`, `eval/ragas_results_async.json`. Note: OpenRouter returned `n=1` instead of `n=3` for `answer_relevancy`. Stage 4's 6 judge timeouts occurred inside Ragas because `RunConfig(timeout=60)` was shorter than `request_timeout=45 × 3` on multi-call metrics (`context_precision` and `faithfulness`), not inside FastAPI.

### 4. Live Concurrency A/B (5 simultaneous `/answer/777` requests)

| Version | Total Wall Time | Per Request | Errors |
| --- | --- | --- | --- |
| Before (sync clients) | `44.16 s` | `38.01 s – 44.16 s` | `0 / 5` |
| **After (`AsyncOpenAI` + pooled `httpx.AsyncClient`)** | **`3.85 s`** | **`3.12 s – 3.84 s`** | **`0 / 5`** |

### 5. Live Langfuse Cloud Trace Breakdown (`langfuse==4.18.0`)

| Span / Component | Measured Latency | Insight |
| --- | --- | --- |
| `rag-search` (total) | `1.86 s` | Full retrieval span with reranking |
| `embedding` | `969 ms` | External query embedding API call |
| `reranking` | `819 ms` | External `cohere/rerank-5-fast` call |
| `PostgreSQL` (Hybrid SQL) | `29.5 ms` | DB is fast; latency is dominated by external APIs |

5-question live mode check (`limit=3`, `project_id=777`):

| # | Question | Mode & Rerank | Latency | Result |
| --- | --- | --- | --- | --- |
| 1 | كم عدد مرات فوز الأوروغواي ببطولة كأس العالم؟ | `hybrid + rerank=true` | `3.69 s` | Correct (`مرتين`) |
| 2 | من هو مكتشف المرو أو الكوارتز؟ | `hybrid + rerank=true` | `2.59 s` | Correct (`بيير وجاك كوري`) |
| 3 | كيف يتصل الجنين بالرحم؟ | `hybrid + rerank=true` | `2.52 s` | Correct (`الحبل السري`) |
| 4 | أين يقع مسجد السلطان عبد المجيد؟ | `hybrid + rerank=false` | `1.77 s` | Missed in top 3 |
| 5 | ما عاصمة جورجيا؟ | `keyword + rerank=false` | `3.58 s` | Missed (passed earlier with rerank) |

---

## Security Guardrails & Distributed Rate Limiting (`feat/security-guardrails`)

Every request to `/api/v1/data/*` and `/api/v1/nlp/*` passes through deterministic security checks (zero extra request parameters required):

| Layer | Behavior | Metric Event (`guardrail_events_total`) |
| --- | --- | --- |
| API Key Auth (`X-API-Key`) | Constant-time `hmac.compare_digest` check against self-generated `APP_API_KEY` (opt-in; disabled if empty in `.env.app`) | `auth_failed` (`HTTP 401`) |
| Rate Limiter (Redis + fallback) | Atomic Lua sliding window on `redis:8.0.3-alpine` (`REDIS_URL`), SHA-256 hashed keys, automatic in-memory fallback if Redis is down | `rate_limited` (`HTTP 429` + `Retry-After`) |
| Direct Prompt Injection | Blocks AR + EN attacks (normalized for diacritics/hamza/whitespace) **before** DB retrieval or LLM calls | `prompt_injection` |
| Confidence Gate | When `rerank=true`, skips the LLM if top calibrated rerank score `< RERANK_MIN_SCORE` (`0.15`) | `low_confidence` |
| Indirect Injection & Chunk PII | Drops poisoned retrieved chunks and masks sensitive data in retrieved context | `indirect_injection`, `pii_redacted` |
| PII & Secret Redaction | Masks secrets → emails → 14-digit Egyptian national IDs → payment cards → phones (preserves years, percentages, gene names like `BRCA1`) | `pii_redacted` |
| Output Leak Guard | Blocks answers echoing `>= 32` normalized characters of the system prompt | `output_leak` |

Environment variables (`docker/env/.env.example.app` + `docker/env/.env.example.redis`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `SECURITY_GUARDRAILS_ENABLED` | `true` | Enable injection, PII, confidence gate, and leak checks |
| `APP_API_KEY` | *(empty)* | Self-generated random key (`python -c "import secrets; print(secrets.token_urlsafe(32))"`) |
| `RATE_LIMIT_ENABLED` | `true` | Enable per-key / per-IP sliding-window rate limiting |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | `60` | Max requests per 60-second window |
| `REDIS_URL` | *(empty)* | `redis://:<password>@redis:6379/0` — enables distributed Redis rate limiter |
| `RERANK_MIN_SCORE` | `0.15` | Minimum calibrated rerank score required to invoke the LLM |

Live verification:
- **43 unit & red-team tests** (14 hybrid/async/retry + 29 security incl. Redis Lua & fallback tests).
- **Live Docker checks**: blocked injection (`< 75 ms`, zero DB/LLM call), off-topic query skipped LLM (`0.001 < 0.150`), PII query redacted 2 items, normal query answered `تبليسي`.
- Live smoke test CLI: `python eval/security_smoke.py --base-url http://localhost --project-id 777 --api-key YOUR_APP_API_KEY`

---

## Quick Start (Docker Compose)

1. Copy the env templates under `docker/env/` and fill in your credentials/API keys:
   - `docker/env/.env.example.app` → `docker/env/.env.app`
   - `docker/env/.env.example.postgres` → `docker/env/.env.postgres`
   - `docker/env/.env.example.redis` → `docker/env/.env.redis` (set `REDIS_PASSWORD` and matching `REDIS_URL` in `.env.app`)
   - `docker/env/.env.example.grafana` → `docker/env/.env.grafana`
   - `docker/env/.env.example.postgres-exporter` → `docker/env/.env.postgres-exporter`
   - *(Optional)* Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` in `docker/env/.env.app` to enable Langfuse Cloud tracing (safely disabled if omitted).
2. Start the stack:
   ```bash
   docker compose -f docker/docker-compose.yml up -d --build
   ```
   Alembic migrations run automatically on startup via `docker/minirag/entrypoint.sh`.
3. Service URLs:
   - FastAPI / Swagger: `http://localhost:8000` (`/docs`) | Nginx: `http://localhost` (`/api/v1/`)
   - Prometheus: `http://localhost:9090` | Grafana: `http://localhost:3000`
   - Redis: `localhost:6379` | Qdrant: `http://localhost:6333` | PostgreSQL: `localhost:5400`

---

## API Usage — All Retrieval Modes

Endpoint: `POST http://localhost/api/v1/nlp/index/answer/{project_id}` (or `/search/{project_id}`):

**1. Best accuracy & balance — Hybrid + Reranking (recommended default):**
```json
{ "text": "ما عاصمة جورجيا؟", "limit": 3, "mode": "hybrid", "rerank": true }
```

**2. Fast Hybrid (no reranking):**
```json
{ "text": "ما عاصمة جورجيا؟", "limit": 5, "mode": "hybrid", "rerank": false }
```

**3. Classic Vector-Only (semantic HNSW / Qdrant fallback):**
```json
{ "text": "ما عاصمة جورجيا؟", "limit": 5, "mode": "vector", "rerank": false }
```

**4. Keyword-Only (Arabic/English GIN FTS, zero embedding cost):**
```json
{ "text": "BRCA1", "limit": 5, "mode": "keyword", "rerank": false }
```

Other endpoints:
- `GET /api/v1/` — App name & version
- `POST /api/v1/data/upload/{project_id}` — Upload `.txt` / `.pdf`
- `POST /api/v1/data/process/{project_id}` — Chunk uploaded file(s)
- `POST /api/v1/nlp/index/push/{project_id}` — Embed and index chunks
- `GET /api/v1/nlp/index/info/{project_id}` — Collection info

---

## All Repository Branches & How to Run Each

| Branch | Stack | `.env.example` Files | Run Command |
| --- | --- | --- | --- |
| `feat/security-guardrails` | Everything in `main` + Prompt Injection/PII Guardrails, API Key Auth, Confidence Gate, Leak Guard, Prometheus Security Counters, Redis Rate Limiter | `docker/env/.env.example.{app,postgres,redis,grafana,postgres-exporter}` | `docker compose -f docker/docker-compose.yml up -d --build` |
| `main` / `feat/hybrid-search-eval` | FastAPI + PGVector Hybrid + Rerank + Async + Langfuse + Prometheus/Grafana + CI | `docker/env/.env.example.{app,postgres,grafana,postgres-exporter}` | `docker compose -f docker/docker-compose.yml up -d --build` |
| `deploying-level` | FastAPI + PGVector + Nginx + Prometheus/Grafana | `docker/env/.env.example.{app,postgres,grafana,postgres-exporter}` | `docker compose -f docker/docker-compose.yml up -d --build` |
| `celery-app` | FastAPI + PGVector + Celery + RabbitMQ + Redis + Flower | `docker/env/.env.example.{app,grafana,postgres,postgres-exporter,rabbitmq,redis}` | `docker compose -f docker/docker-compose.yml up -d --build` |
| `saving-embeddings-using-PGvector` | FastAPI + PostgreSQL + pgvector | `src/.env.example`, `docker/.env.example` | `docker compose -f docker/docker-compose.yml up -d` → `alembic upgrade head` → `uvicorn main:app --app-dir src` |
| `postgres_branch` | FastAPI + PostgreSQL + local Qdrant | `src/.env.example`, `docker/.env.example` | `docker compose -f docker/docker-compose.yml up -d` → `alembic upgrade head` → `uvicorn main:app --app-dir src` |
| `rag_answer_with_local_ollama` | FastAPI + MongoDB + local Qdrant + local Ollama (`qwen3:8`) | `.env.example` | `ollama pull qwen3:8` → `docker compose -f docker/docker-compose.yml up -d` → `uvicorn main:app --app-dir src` |
| `mongodb-qdrant-rag-v1` | FastAPI + MongoDB + local Qdrant | `src/.env.example`, `docker/.env.example` | `docker compose -f docker/docker-compose.yml up -d` → `uvicorn main:app --app-dir src` |

---

## Running Tests & Evaluation

```bash
# Lint & 43 unit/security tests (matches GitHub Actions CI)
pip install -r src/requirements.txt pytest ruff
ruff check --select E9,F63,F7,F82 src eval tests
pytest -q tests/

# Verify Langfuse Cloud authentication inside the running container
docker exec fastapi python -c "from langfuse import get_client; print(get_client().auth_check())"

# Retrieval benchmark (zero extra deps)
python eval/evaluate.py --base-url http://localhost --project-id 777 --dataset eval/tydiqa_ar_golden.json --limit 50 --k 5

# Optional Ragas evaluation in isolated venv
python -m venv .venv-eval
.venv-eval/bin/pip install -r eval/requirements-eval.txt
.venv-eval/bin/python eval/evaluate.py --base-url http://localhost --project-id 777 --dataset eval/tydiqa_ar_golden.json --modes hybrid --k 3 --limit 50 --with-ragas
```

Gitignored local artifacts (recreate corpus via `eval/prepare_tydiqa.py`): `eval/tydiqa_ar_corpus.txt`, `eval/tydiqa_ar_passages.json`, `eval/last_results.json`, `.venv-eval/`, and all real `.env*` files.
