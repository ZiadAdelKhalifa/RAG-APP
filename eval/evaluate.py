#!/usr/bin/env python3
"""Evaluate RAG retrieval modes and optional Ragas metrics with unified schema."""
import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

_AR_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")


def _post_json(url: str, payload: dict, timeout: int = 45, api_key: str | None = None) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _normalize(text: str) -> str:
    cleaned = _AR_DIACRITICS.sub("", text or "")
    cleaned = re.sub(r"[أإآٱ]", "ا", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _matches_boundary(haystack: str, needle: str) -> bool:
    norm_h = _normalize(haystack)
    norm_n = _normalize(needle)
    if not norm_n:
        return False
    # Enforce digit/word boundaries so e.g. "2" does not match "2002" and "10" does not match "110"
    escaped = re.escape(norm_n)
    left = r"(?<!\d)" if norm_n[0].isdigit() else r"(?<![\w\u0621-\u064A])"
    right = r"(?!\d)" if norm_n[-1].isdigit() else r"(?![\w\u0621-\u064A])"
    return re.search(f"{left}{escaped}{right}", norm_h, re.IGNORECASE) is not None


def _is_relevant(doc: dict, item: dict) -> bool:
    gold_id = item.get("gold_chunk_id")
    if gold_id is not None and doc.get("chunk_id") is not None:
        return str(doc["chunk_id"]) == str(gold_id)
    text = doc.get("text", "")
    gold_passage = item.get("gold_passage")
    if gold_passage:
        return _normalize(gold_passage) in _normalize(text)
    return any(_matches_boundary(text, sub) for sub in item.get("expected_substrings", []))


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = (pct / 100.0) * (len(xs) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(xs[lo], 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (idx - lo), 1)


def _split_dataset(dataset: list[dict], split: str, seed: int, dev_size: int, test_size: int) -> list[dict]:
    if split == "all":
        return list(dataset)
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    dev_idx = indices[:dev_size]
    test_idx = indices[dev_size:dev_size + test_size] if test_size > 0 else indices[dev_size:]
    chosen = dev_idx if split == "dev" else test_idx
    return [dataset[i] for i in chosen]


def evaluate_retrieval(
    base_url: str,
    project_id: int,
    dataset: list[dict],
    modes: list[str],
    k: int,
    rerank: bool = False,
    api_key: str | None = None,
    min_interval: float = 0.0,
):
    url = f"{base_url.rstrip('/')}/api/v1/nlp/index/search/{project_id}"
    summary = {}

    for mode in modes:
        hits1 = 0
        hits = 0
        mrr_total = 0.0
        ndcg_total = 0.0
        reranked_count = 0
        latencies_ms = []
        per_item = []

        for item in dataset:
            q = item["question"]
            t0 = time.perf_counter()
            try:
                data = _post_json(
                    url,
                    {"text": q, "limit": k, "mode": mode, "rerank": rerank},
                    api_key=api_key,
                )
                results = data.get("results", [])
                effective_mode = data.get("mode", mode)
                was_reranked = bool(data.get("reranked", False))
            except urllib.error.HTTPError as e:
                results = []
                effective_mode = f"error:{e.code}"
                was_reranked = False
            dt = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt)
            reranked_count += int(was_reranked)
            if min_interval > 0:
                rem = min_interval - (dt / 1000.0)
                if rem > 0:
                    time.sleep(rem)

            rr = 0.0
            ndcg = 0.0
            hit = False
            for rank, doc in enumerate(results, start=1):
                if _is_relevant(doc, item):
                    hit = True
                    rr = 1.0 / rank
                    ndcg = 1.0 / math.log2(rank + 1)
                    if rank == 1:
                        hits1 += 1
                    break

            hits += int(hit)
            mrr_total += rr
            ndcg_total += ndcg
            per_item.append({
                "id": item.get("id"),
                "question": q,
                "hit": hit,
                "rr": round(rr, 4),
                "ndcg": round(ndcg, 4),
                "latency_ms": round(dt, 1),
                "effective_mode": effective_mode,
                "reranked": was_reranked,
            })

        n = len(dataset) or 1
        summary[mode] = {
            "n": len(dataset),
            "hit_rate_at_1": round(hits1 / n, 4),
            "hit_rate_at_k": round(hits / n, 4),
            "mrr_at_k": round(mrr_total / n, 4),
            "ndcg_at_k": round(ndcg_total / n, 4),
            "avg_latency_ms": round(sum(latencies_ms) / n, 1),
            "p50_latency_ms": _percentile(latencies_ms, 50),
            "p95_latency_ms": _percentile(latencies_ms, 95),
            "reranked_count": reranked_count,
            "items": per_item,
        }

    return summary


def run_ragas(
    base_url: str,
    project_id: int,
    dataset: list[dict],
    mode: str,
    k: int,
    rerank: bool = False,
    api_key: str | None = None,
    per_item_csv: Path | None = None,
    judge_retries: int = 1,
):
    try:
        import math as _m
        from datasets import Dataset
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas import RunConfig, evaluate
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
    except ImportError:
        print(
            "\nRagas is not installed in this environment.\n"
            "Install optional eval deps in a separate venv:\n"
            "  python -m venv .venv-eval && .venv-eval\\Scripts\\pip install -r eval/requirements-eval.txt",
            file=sys.stderr,
        )
        return None

    llm_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_api = os.getenv("OPENROUTER_API_URL") or os.getenv("OPENAI_BASE_URL") or "https://openrouter.ai/api/v1"
    if not llm_key:
        print("Set OPENROUTER_API_KEY or OPENAI_API_KEY before running --with-ragas.", file=sys.stderr)
        return None

    answer_url = f"{base_url.rstrip('/')}/api/v1/nlp/index/answer/{project_id}"
    rows = {"user_input": [], "response": [], "retrieved_contexts": [], "reference": []}
    meta_rows = []
    for idx, item in enumerate(dataset, 1):
        t0 = time.perf_counter()
        a_res = _post_json(
            answer_url,
            {"text": item["question"], "limit": k, "mode": mode, "rerank": rerank},
            api_key=api_key,
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        # Use the exact sanitized contexts returned by /answer (no separate /search call)
        contexts = a_res.get("contexts") or []
        rows["user_input"].append(item["question"])
        rows["response"].append(a_res.get("answer", ""))
        rows["retrieved_contexts"].append(contexts)
        rows["reference"].append(item.get("reference_answer", ""))
        meta_rows.append({
            "id": item.get("id"),
            "effective_mode": a_res.get("mode", mode),
            "reranked": bool(a_res.get("reranked", False)),
            "answer_latency_ms": dt_ms,
            "num_contexts": len(contexts),
        })
        if idx % 10 == 0:
            print(f"  collected {idx}/{len(dataset)} RAG responses...", flush=True)

    judge_model = os.getenv("EVAL_JUDGE_MODEL", "openai/gpt-4o-mini")
    llm = ChatOpenAI(
        model=judge_model,
        api_key=llm_key,
        base_url=base_api,
        temperature=0,
        request_timeout=45,
        max_retries=2,
    )
    embeddings = OpenAIEmbeddings(
        model=os.getenv("EVAL_EMBEDDING_MODEL", "openai/text-embedding-3-small"),
        api_key=llm_key,
        base_url=base_api,
        request_timeout=45,
        max_retries=2,
    )
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    run_cfg = RunConfig(max_workers=4, max_retries=2, timeout=150)

    df = evaluate(Dataset.from_dict(rows), metrics=metrics, llm=llm, embeddings=embeddings, run_config=run_cfg).to_pandas()
    metric_cols = [c for c in ("faithfulness", "answer_relevancy", "context_precision", "context_recall") if c in df.columns]

    # Retry NaN judge rows so transient timeouts do not skew sample size
    for attempt in range(judge_retries):
        nan_indices = [i for i in range(len(df)) if any(_m.isnan(float(df.at[i, c])) if df.at[i, c] is not None else True for c in metric_cols)]
        if not nan_indices:
            break
        print(f"  retrying {len(nan_indices)} incomplete Ragas rows (pass {attempt + 1}/{judge_retries})...", flush=True)
        sub_rows = {k_: [rows[k_][i] for i in nan_indices] for k_ in rows}
        retry_df = evaluate(Dataset.from_dict(sub_rows), metrics=metrics, llm=llm, embeddings=embeddings, run_config=run_cfg).to_pandas()
        for local_i, orig_i in enumerate(nan_indices):
            for c in metric_cols:
                cur = df.at[orig_i, c]
                nxt = retry_df.at[local_i, c]
                if (cur is None or _m.isnan(float(cur))) and nxt is not None and not _m.isnan(float(nxt)):
                    df.at[orig_i, c] = nxt

    summary = {}
    for c in metric_cols:
        series = df[c].dropna()
        summary[c] = {
            "mean": round(float(series.mean()), 4) if len(series) else None,
            "n_valid": int(len(series)),
            "n_total": int(len(df)),
        }

    items_out = []
    for i in range(len(df)):
        rec = dict(meta_rows[i])
        rec["question"] = rows["user_input"][i]
        rec["response"] = rows["response"][i]
        rec["reference"] = rows["reference"][i]
        for c in metric_cols:
            val = df.at[i, c]
            rec[c] = None if (val is None or _m.isnan(float(val))) else round(float(val), 4)
        items_out.append(rec)

    csv_path_str = None
    if per_item_csv is not None and items_out:
        csv_path_str = str(per_item_csv)
        fieldnames = list(items_out[0].keys())
        with per_item_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(items_out)

    return {
        "mode": mode,
        "rerank_requested": rerank,
        "judge_model": judge_model,
        "summary": summary,
        "per_item_csv": csv_path_str,
        "items": items_out,
    }


def print_markdown_table(summary: dict, k: int):
    print(f"\n| Mode | Hit@1 | Hit@{k} | MRR@{k} | nDCG@{k} | Avg ms | p50 ms | p95 ms | Reranked | N |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for mode, stats in summary.items():
        print(
            f"| `{mode}` | {stats['hit_rate_at_1']:.2%} | {stats['hit_rate_at_k']:.2%} | "
            f"{stats['mrr_at_k']:.4f} | {stats['ndcg_at_k']:.4f} | {stats['avg_latency_ms']:.1f} | "
            f"{stats['p50_latency_ms']:.1f} | {stats['p95_latency_ms']:.1f} | "
            f"{stats['reranked_count']}/{stats['n']} | {stats['n']} |"
        )


def main():
    parser = argparse.ArgumentParser(description="Benchmark RAG retrieval modes and optional Ragas metrics.")
    parser.add_argument("--base-url", default="http://127.0.0.1")
    parser.add_argument("--project-id", type=int, default=66)
    parser.add_argument("--api-key", default=os.getenv("APP_API_KEY") or None)
    parser.add_argument("--dataset", default=str(Path(__file__).with_name("golden_dataset.json")))
    parser.add_argument("--modes", nargs="+", default=["vector", "keyword", "hybrid"])
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-size", type=int, default=200)
    parser.add_argument("--test-size", type=int, default=200)
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N items after splitting (0 = all).")
    parser.add_argument("--output", default=str(Path(__file__).with_name("last_results.json")))
    parser.add_argument("--with-ragas", action="store_true")
    parser.add_argument("--ragas-mode", default="hybrid")
    parser.add_argument("--judge-retries", type=int, default=1)
    parser.add_argument("--min-interval", type=float, default=0.0, help="Min seconds per request to stay under rate limits.")
    args = parser.parse_args()

    full_dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    dataset = _split_dataset(full_dataset, args.split, args.seed, args.dev_size, args.test_size)
    if args.limit and args.limit > 0:
        dataset = dataset[:args.limit]

    summary = evaluate_retrieval(
        args.base_url, args.project_id, dataset, args.modes, args.k,
        rerank=args.rerank, api_key=args.api_key, min_interval=args.min_interval,
    )
    print_markdown_table(summary, args.k)

    out_path = Path(args.output)
    out = {
        "meta": {
            "k": args.k,
            "project_id": args.project_id,
            "dataset": str(args.dataset),
            "split": args.split,
            "seed": args.seed,
            "dev_size": args.dev_size,
            "test_size": args.test_size,
            "n_items": len(dataset),
            "modes": args.modes,
            "rerank_requested": args.rerank,
        },
        "retrieval": summary,
    }
    if args.with_ragas:
        csv_path = out_path.with_suffix(".per_item.csv")
        ragas_res = run_ragas(
            args.base_url, args.project_id, dataset, args.ragas_mode, args.k,
            rerank=args.rerank, api_key=args.api_key,
            per_item_csv=csv_path, judge_retries=args.judge_retries,
        )
        if ragas_res is not None:
            out["ragas"] = ragas_res
            print("\nRagas scores (mean, n_valid/n_total):")
            for m, stats in ragas_res["summary"].items():
                print(f"  {m}: {stats['mean']} (n={stats['n_valid']}/{stats['n_total']})")

    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
