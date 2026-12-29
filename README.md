# RAG-APP (`feat/hybrid-search-eval`)

Production-ready Arabic & English **Retrieval-Augmented Generation (RAG)** API built with **FastAPI**, **PostgreSQL + pgvector**, **native Hybrid Search (Weighted RRF + Arabic/Simple FTS)**, **Prometheus + Grafana** monitoring, **GitHub Actions CI**, and a **921-question TyDi QA Arabic + Ragas** evaluation suite.

> Simplified Arabic engineering report (PDF, 7 pages): [`docs/feat-hybrid-search-eval-report.pdf`](docs/feat-hybrid-search-eval-report.pdf)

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
   Reranker (cohere/rerank-5-fast, optional) ──► Top 3 Chunks
          │
          ▼
   Generator (openai/gpt-4.1-mini, Arabic few-shot) ──► Concise Answer
```

| Role | Model ID (via OpenRouter) | Price (per 1M tokens) | Purpose |
| --- | --- | --- | --- |
| Embedding | `openai/text-embedding-3-small` | `$0.02` | Indexing + query vectors (`<$0.01` for full 842-passage / 921-Q set) |
| Reranking | `cohere/rerank-5-fast` | `$0.02` | Reorders top-20 hybrid candidates (`~$0.02–$0.04` per 921 queries) |
| Generation | `openai/gpt-4.1-mini` | `$0.40 in / $1.60 out` | Concise 1-sentence Arabic/English RAG answer |

---

## Key Capabilities

- **Native Hybrid Search (zero extra infrastructure):** Combines `pgvector` HNSW cosine similarity with PostgreSQL `to_tsvector('arabic' || 'simple')` GIN full-text search using config-driven **Weighted Reciprocal Rank Fusion** (`HYBRID_VEC_WEIGHT=0.8`, `HYBRID_KW_WEIGHT=0.2`, `HYBRID_RRF_K=10`).
- **Optional Cross-Encoder Reranking (OpenRouter):** Fetches top-20 hybrid candidates and reranks via `POST /api/v1/rerank` (`cohere/rerank-5-fast`, `$0.02 / 1M` tokens, zero extra dependencies/API keys) with graceful fallback to retrieval order. Toggle globally via `RERANK_ENABLED` or per request with `"rerank": true/false`.
- **Arabic-aware query normalization:** Strips diacritics/tatweel, normalizes hamzas, filters common Arabic/English stopwords, and expands `ال` forms while preserving exact English/alphanumeric tokens (e.g., `BRCA1`, `200,000`).
- **Hardened API & DB layer:** Safe table identifier validation against SQL injection, Pydantic bounds (`text`: 1–2000 chars, `limit`: 1–50), dynamic Alembic DB URL from env vars, and graceful SQL fallback (`hybrid` → `vector`, `keyword` → `[]`).
- **Observable Docker stack:** 8 containers (`fastapi`, `nginx`, `pgvector`, `qdrant`, `prometheus`, `grafana`, `node-exporter`, `postgres-exporter`).
- **Automated CI:** GitHub Actions workflow ([ci.yml](.github/workflows/ci.yml)) running `ruff` syntax checks, `compileall`, and `pytest tests/`.

---

## Evaluation Benchmarks

### 1. Retrieval Benchmark — TyDi QA Arabic (`secondary_task` validation)
- **Dataset:** 921 real Arabic QA pairs across 842 unique Wikipedia passages (~672 KB / 1,175 chunks, indexed on `project_id=777`).
- **Embedding model:** `openai/text-embedding-3-small` (`$0.02 / 1M` tokens — full indexing + 921 queries cost **`<$0.01`**).

| Mode | Hit@1 | Hit@5 | MRR@5 | Avg DB Latency | Questions |
| --- | --- | --- | --- | --- | --- |
| `keyword` (`arabic \|\| simple` + GIN) | 51.68% | 77.52% | 0.6169 | 22.96 ms | 921 |
| `vector` (`text-embedding-3-small` + HNSW) | 80.46% | 92.07% | 0.8528 | 8.46 ms | 921 |
| `hybrid` (naive RRF `50/50`, `k=60`) | 73.72% | 91.64% | 0.8100 | 26.23 ms | 921 |
| **`hybrid` (tuned Weighted RRF `0.80/0.20`, `k=10`)** | **80.67%** | **92.62%** | **0.8584** | **29.54 ms** | **921** |

- **Generalization check (held-out 461-question split):** `MRR@5` improved from `0.8467` (`vector`) to **`0.8519`** (`hybrid`), and `Hit@5` from `92.41%` to **`92.62%`**.
- **Latency trade-off:** Tuning prevented the naive 50/50 RRF drop (`0.8528 → 0.8100`) and added only **+21 ms** inside PostgreSQL (negligible next to ~600–800 ms external query embedding API latency). `keyword` mode runs in **23–70 ms** with zero embedding cost.

### 2. End-to-End 3-Stage Ablation — Ragas `0.4.4` (same 50-item TyDi QA Arabic sample)
- **Judge & embedding model:** `openai/gpt-4o-mini` & `openai/text-embedding-3-small` via OpenRouter (`max_workers=4` on final run → **`0/200` timeouts**).

| Stage | Configuration | Hit@1 | MRR | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Timeouts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **1. Baseline** | `hybrid` (`k=5`), `gpt-4o-mini`, `en` prompt | `82.00%` | `0.8833` | `0.9184` | `0.6462` | `0.9152` | `0.9600` | `6/200` |
| **2. Prompt Fix** | `hybrid` (`k=5`), `gpt-4o-mini`, concise prompt | `82.00%` | `0.8833` | `0.9062` | `0.7134` | `0.8595` | `0.9800` | `25/200` |
| **3. Final** | **`hybrid + cohere/rerank-5-fast` (`k=3`), `gpt-4.1-mini`, `ar` few-shot** | **`98.00%`** | **`0.9800`** | **`0.9400`** | **`0.7456`** | **`0.9767`** | **`1.0000`** | **`0/200`** |
| **Total Gain** | Stage 1 → Stage 3 | **`+16.0 pp`** | **`+0.0967`** | **`+0.0216`** | **`+0.0994`** | **`+0.0615`** | **`+0.0400`** | — |

> Saved artifacts: `eval/ragas_results.json`, `eval/ragas_results_after_prompt_fix.json`, `eval/ragas_results_final_rerank.json`. Note: OpenRouter returned 1 generation instead of `n=3` for `answer_relevancy`, and `hybrid + rerank` API latency ranged from `2.45 s` to `8.98 s` depending on OpenRouter load.

### 3. Reranker Benchmark — `cohere/rerank-5-fast` (same 50-item TyDi QA Arabic sample)
- **Setup:** Retrieve top-20 candidates via `hybrid`, rerank to top-5 via OpenRouter `POST /api/v1/rerank` (`$0.02 / 1M` tokens).

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg Latency |
| --- | --- | --- | --- | --- | --- |
| `hybrid` (`rerank=false`) | 82.00% | 96.00% | 96.00% | 0.8833 | 630.7 ms |
| **`hybrid + rerank` (`cohere/rerank-5-fast`)** | **98.00%** | **98.00%** | **98.00%** | **0.9800** | **2,454.9 ms** |

- **Proof on `limit=3` (*"ما هي عاصمة جورجيا؟"*):** `rerank=false` missed the chunk and answered *not mentioned*, while `rerank=true` promoted `تبليسي` to **`#1`** and answered correctly.
- **Trade-off:** `+16.0 pp` `Hit@1` (`49/50` queries ranked `#1`!) at the cost of `+1.8 s` API latency; configurable per request so fast callers can pass `"rerank": false`.

---

## Quick Start (Docker Compose)

1. Copy the env templates under `docker/env/` and fill in your credentials and API key:
   - `docker/env/.env.example.app` → `docker/env/.env.app`
   - `docker/env/.env.example.postgres` → `docker/env/.env.postgres`
   - `docker/env/.env.example.grafana` → `docker/env/.env.grafana`
   - `docker/env/.env.example.postgres-exporter` → `docker/env/.env.postgres-exporter`
2. Start the stack:
   ```bash
   docker compose -f docker/docker-compose.yml up --build -d
   ```
   Alembic migrations run automatically on startup via `docker/minirag/entrypoint.sh`.
3. Service URLs:
   - FastAPI (direct / Swagger): `http://localhost:8000` (`/docs`)
   - Nginx reverse proxy: `http://localhost` (`/api/v1/`)
   - Prometheus: `http://localhost:9090` | Grafana: `http://localhost:3000`
   - Qdrant: `http://localhost:6333` | PostgreSQL: `localhost:5400`

---

## API Endpoints (`/api/v1`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/v1/` | App name and version |
| `POST` | `/api/v1/data/upload/{project_id}` | Upload a `.txt` or `.pdf` file |
| `POST` | `/api/v1/data/process/{project_id}` | Chunk uploaded file(s) and save to PostgreSQL |
| `POST` | `/api/v1/nlp/index/push/{project_id}` | Embed chunks and index into PGVector/Qdrant |
| `GET` | `/api/v1/nlp/index/info/{project_id}` | Collection metadata and record count |
| `POST` | `/api/v1/nlp/index/search/{project_id}` | Search with `mode`: `"hybrid"` (default), `"vector"`, or `"keyword"` |
| `POST` | `/api/v1/nlp/index/answer/{project_id}` | Retrieve context (`mode` supported) and generate a RAG answer |

Example search/answer request (reproducible on `project_id=777`, expected: `تبليسي`):
```json
{
  "text": "ما عاصمة جورجيا؟",
  "limit": 3,
  "mode": "hybrid",
  "rerank": true
}
```

---

## Evaluation Artifacts & Limitations

- **Tracked:** `eval/golden_dataset.json` (12 QAs for `project_id=66`), `eval/tydiqa_ar_golden.json` (921 QAs for `project_id=777`), `eval/tydiqa_results*.json`, `eval/rerank_sample50_results.json`, `eval/ragas_results*.json`, and `docs/feat-hybrid-search-eval-report.pdf`.
- **Gitignored (recreate locally via `eval/prepare_tydiqa.py`):** `eval/tydiqa_ar_corpus.txt`, `eval/tydiqa_ar_passages.json`, `eval/last_results.json`, `.venv-eval/`.
- **Limitations & next steps:**
  - Reranking was benchmarked on a representative 50-question sample, not all 921 questions yet.
  - Hybrid search is implemented for PostgreSQL/`pgvector`; Qdrant gracefully falls back to `vector` mode.
  - Next roadmap items: **source citations** (file/page/chunk metadata per answer) and **SSE streaming**.

---

## Running Tests & Evaluation

```bash
# Unit tests (CI)
pip install -r src/requirements.txt pytest ruff
ruff check --select E9,F63,F7,F82 src eval tests
pytest -q tests/

# Retrieval benchmark (zero extra deps)
python eval/evaluate.py --base-url http://localhost --project-id 777 --dataset eval/tydiqa_ar_golden.json --limit 50 --k 5

# Optional Ragas evaluation in an isolated venv (keeps src/requirements.txt clean)
python -m venv .venv-eval
.venv-eval/bin/pip install -r eval/requirements-eval.txt
.venv-eval/bin/python eval/evaluate.py --base-url http://localhost --project-id 777 --dataset eval/tydiqa_ar_golden.json --modes hybrid --k 3 --limit 50 --with-ragas
```
