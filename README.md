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

All clean ablations below use a deterministic held-out split (`seed=42`, `dev=200`, `test=150`, `project_id=777`) of **TyDi QA Arabic**, strict word/digit-boundary matching (`eval/evaluate.py`), explicit `--rerank` / `--no-rerank` flags, and actual `reranked` status reported by the API. Every result JSON shares one unified schema with matching per-item CSV scores (`eval/ablation_ragas_k3_rerank.per_item.csv`).

### 1. Held-Out Retrieval Mode Comparison (`k=5`, `rerank=false`, `N=150`)

| Mode | Hit@1 | Hit@5 | MRR@5 | nDCG@5 | Avg ms | p50 ms | p95 ms | Reranked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `keyword` (GIN FTS, `arabic \|\| simple`) | 55.33% | 78.00% | 0.6403 | 0.6754 | 61.4 | 53.4 | 107.0 | 0/150 |
| `vector` (`text-embedding-3-small` + HNSW) | 80.67% | 89.33% | 0.8419 | 0.8549 | 699.2 | 644.0 | 878.3 | 0/150 |
| **`hybrid` (Weighted RRF `0.80/0.20`, `k=10`)** | **82.00%** | **90.67%** | **0.8583** | **0.8707** | **689.0** | **668.3** | **823.6** | **0/150** |

Artifact: `eval/ablation_retrieval_k5.json`.

### 2. Isolated Reranker Ablation (fixed `mode=hybrid`, fixed `k=3`, `N=150`)

| Config | Hit@1 | Hit@3 | MRR@3 | nDCG@3 | Avg ms | p50 ms | p95 ms | Reranked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `hybrid` (`rerank=false`) | 82.00% | 90.00% | 0.8567 | 0.8679 | 685.6 | 651.7 | 801.8 | 0/150 |
| **`hybrid` (`rerank=true`, `cohere/rerank-5-fast`)** | **92.67%** | **94.00%** | **0.9322** | **0.9342** | **1,166.7** | **1,139.7** | **1,329.1** | **150/150** |
| **Delta** | **`+10.67 pp`** | **`+4.00 pp`** | **`+0.0755`** | **`+0.0663`** | **`+481.1 ms`** | **`+488.0 ms`** | **`+527.3 ms`** | — |

Artifacts: `eval/ablation_hybrid_k3_norerank.json`, `eval/ablation_hybrid_k3_rerank.json`.

### 3. Single-Call `/answer` + Ragas (held-out `test[:50]`, `hybrid`, `k=3`, `rerank=true`)

Evaluated using the exact post-sanitization `contexts` returned by `/answer` (no separate `/search` call), judge model `openai/gpt-4o-mini`, with `--judge-retries 2`:

| Metric | Mean | Valid (`n_valid / n_total`) |
| --- | --- | --- |
| `faithfulness` | **`0.9300`** | `50 / 50` |
| `answer_relevancy` | **`0.7432`** | `50 / 50` |
| `context_precision` | **`0.9567`** | `50 / 50` |
| `context_recall` | **`0.9600`** | `50 / 50` |

Retrieval on the same 50-item slice: Hit@1 `96.00%`, Hit@3 `96.00%`, MRR@3 `0.9600`, nDCG@3 `0.9600`, `p50=1,192.8 ms`, `p95=1,775.7 ms`, `50/50` reranked. Artifacts: `eval/ablation_ragas_k3_rerank.json`, `eval/ablation_ragas_k3_rerank.per_item.csv`. Note: OpenRouter returned `n=1` instead of `n=3` for `answer_relevancy`.

### 4. Generation Model & Prompt Comparison (Historical — separate from retrieval)

| Stage | Config | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Errors |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Baseline | `k=5 \| gpt-4o-mini \| en` | `0.9184` | `0.6462` | `0.9152` | `0.9600` | `6 / 200` |
| 2. Prompt Fix | `k=5 \| gpt-4o-mini \| concise` | `0.9062` | `0.7134` | `0.8595` | `0.9800` | `25 / 200` |
| 3. Rerank + Model | `k=3 \| rerank \| gpt-4.1-mini \| ar` | `0.9400` | `0.7456` | `0.9767` | `1.0000` | `0 / 200` |
| 4. Async + Retries | `async \| pool \| retry \| k=3 \| gpt-4.1-mini` | `0.9420` | `0.7353` | `0.9746` | `1.0000` | `6 / 200` |

Historical artifacts preserved: `eval/ragas_results.json`, `eval/ragas_results_after_prompt_fix.json`, `eval/ragas_results_final_rerank.json`, `eval/ragas_results_async.json`.

### 5. Live Concurrency A/B & Langfuse Trace Breakdown

| Version (5 concurrent `/answer/777` calls) | Wall Time | Per Request | Errors |
| --- | --- | --- | --- |
| Before (sync clients) | `44.16 s` | `38.01 s – 44.16 s` | `0 / 5` |
| **After (`AsyncOpenAI` + pooled `httpx.AsyncClient`)** | **`3.85 s`** | **`3.12 s – 3.84 s`** | **`0 / 5`** |

Langfuse Cloud (`langfuse==4.18.0`) single-trace retrieval breakdown: `rag-search` `1.86 s` (`embedding` `969 ms` + `reranking` `819 ms` + **`PostgreSQL Hybrid SQL` `29.5 ms`**).
Prompt-injection false-positive check across all **921** TyDi QA Arabic questions: **`0 / 921`**.

---

## Reproducible Clean Ablation (`seed=42`)

```bash
# 1. Held-out retrieval ablation: vector vs keyword vs hybrid (no rerank)
python eval/evaluate.py --base-url http://localhost --project-id 777 \
  --dataset eval/tydiqa_ar_golden.json --split test --seed 42 --dev-size 200 --test-size 150 \
  --modes vector keyword hybrid --no-rerank --k 5 --min-interval 1.05 --output eval/ablation_retrieval_k5.json

# 2. Isolated reranker ablation at fixed k=3 (same split, same mode)
python eval/evaluate.py --base-url http://localhost --project-id 777 \
  --dataset eval/tydiqa_ar_golden.json --split test --seed 42 --dev-size 200 --test-size 150 \
  --modes hybrid --no-rerank --k 3 --min-interval 1.05 --output eval/ablation_hybrid_k3_norerank.json

python eval/evaluate.py --base-url http://localhost --project-id 777 \
  --dataset eval/tydiqa_ar_golden.json --split test --seed 42 --dev-size 200 --test-size 150 \
  --modes hybrid --rerank --k 3 --min-interval 1.05 --output eval/ablation_hybrid_k3_rerank.json

# 3. Single-call /answer + Ragas (writes *.per_item.csv with n_valid counts)
.venv-eval/bin/python eval/evaluate.py --base-url http://localhost --project-id 777 \
  --dataset eval/tydiqa_ar_golden.json --split test --seed 42 --dev-size 200 --test-size 150 --limit 50 \
  --modes hybrid --rerank --k 3 --min-interval 1.05 --with-ragas --judge-retries 2 --output eval/ablation_ragas_k3_rerank.json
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
