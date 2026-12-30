#!/usr/bin/env python3
"""Evaluate RAG retrieval modes (vector vs keyword vs hybrid) and optional Ragas metrics."""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def _post_json(url: str, payload: dict, timeout: int = 45) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _is_relevant(text: str, expected_substrings: list[str]) -> bool:
    return any(sub in text for sub in expected_substrings)


def evaluate_retrieval(base_url: str, project_id: int, dataset: list[dict], modes: list[str], k: int):
    url = f"{base_url.rstrip('/')}/api/v1/nlp/index/search/{project_id}"
    summary = {}

    for mode in modes:
        hits1 = 0
        hits = 0
        mrr_total = 0.0
        latencies_ms = []
        per_item = []

        for item in dataset:
            q = item["question"]
            expected = item["expected_substrings"]
            t0 = time.perf_counter()
            try:
                data = _post_json(url, {"text": q, "limit": k, "mode": mode})
                results = data.get("results", [])
                effective_mode = data.get("mode", mode)
            except urllib.error.HTTPError as e:
                results = []
                effective_mode = f"error:{e.code}"
            dt = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt)

            rr = 0.0
            hit = False
            for rank, doc in enumerate(results, start=1):
                if _is_relevant(doc.get("text", ""), expected):
                    hit = True
                    rr = 1.0 / rank
                    if rank == 1:
                        hits1 += 1
                    break

            hits += int(hit)
            mrr_total += rr
            per_item.append({
                "question": q,
                "hit": hit,
                "rr": round(rr, 4),
                "latency_ms": round(dt, 1),
                "effective_mode": effective_mode,
            })

        n = len(dataset) or 1
        summary[mode] = {
            "n": len(dataset),
            "hit_rate_at_1": round(hits1 / n, 4),
            "hit_rate_at_k": round(hits / n, 4),
            "mrr_at_k": round(mrr_total / n, 4),
            "avg_latency_ms": round(sum(latencies_ms) / n, 1),
            "items": per_item,
        }

    return summary


def run_ragas(base_url: str, project_id: int, dataset: list[dict], mode: str, k: int):
    try:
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

    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_api = os.getenv("OPENROUTER_API_URL") or os.getenv("OPENAI_BASE_URL") or "https://openrouter.ai/api/v1"
    if not api_key:
        print("Set OPENROUTER_API_KEY or OPENAI_API_KEY before running --with-ragas.", file=sys.stderr)
        return None

    search_url = f"{base_url.rstrip('/')}/api/v1/nlp/index/search/{project_id}"
    answer_url = f"{base_url.rstrip('/')}/api/v1/nlp/index/answer/{project_id}"

    rows = {"user_input": [], "response": [], "retrieved_contexts": [], "reference": []}
    for idx, item in enumerate(dataset, 1):
        s_res = _post_json(search_url, {"text": item["question"], "limit": k, "mode": mode})
        a_res = _post_json(answer_url, {"text": item["question"], "limit": k, "mode": mode})
        rows["user_input"].append(item["question"])
        rows["response"].append(a_res.get("answer", ""))
        rows["retrieved_contexts"].append([r.get("text", "") for r in s_res.get("results", [])])
        rows["reference"].append(item.get("reference_answer", ""))
        if idx % 10 == 0:
            print(f"  collected {idx}/{len(dataset)} RAG responses...", flush=True)

    llm = ChatOpenAI(
        model=os.getenv("EVAL_JUDGE_MODEL", "openai/gpt-4o-mini"),
        api_key=api_key,
        base_url=base_api,
        temperature=0,
        request_timeout=45,
        max_retries=2,
    )
    embeddings = OpenAIEmbeddings(
        model=os.getenv("EVAL_EMBEDDING_MODEL", "openai/text-embedding-3-small"),
        api_key=api_key,
        base_url=base_api,
        request_timeout=45,
        max_retries=2,
    )
    scores = evaluate(
        Dataset.from_dict(rows),
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=4, max_retries=2, timeout=60),
    )
    df = scores.to_pandas()
    means = df.select_dtypes(include="number").mean(numeric_only=True).to_dict()
    return {metric: round(float(val), 4) for metric, val in means.items()}


def print_markdown_table(summary: dict, k: int):
    print(f"\n| Mode | Hit@1 | Hit@{k} | MRR@{k} | Avg Latency (ms) | Questions |")
    print("| --- | --- | --- | --- | --- | --- |")
    for mode, stats in summary.items():
        print(
            f"| `{mode}` | {stats['hit_rate_at_1']:.2%} | {stats['hit_rate_at_k']:.2%} | "
            f"{stats['mrr_at_k']:.4f} | {stats['avg_latency_ms']:.1f} | {stats['n']} |"
        )


def main():
    parser = argparse.ArgumentParser(description="Benchmark RAG retrieval modes and optional Ragas metrics.")
    parser.add_argument("--base-url", default="http://127.0.0.1")
    parser.add_argument("--project-id", type=int, default=66)
    parser.add_argument("--dataset", default=str(Path(__file__).with_name("golden_dataset.json")))
    parser.add_argument("--modes", nargs="+", default=["vector", "keyword", "hybrid"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only the first N items (0 = all).")
    parser.add_argument("--output", default=str(Path(__file__).with_name("last_results.json")))
    parser.add_argument("--with-ragas", action="store_true")
    parser.add_argument("--ragas-mode", default="hybrid")
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    if args.limit and args.limit > 0:
        dataset = dataset[:args.limit]
    summary = evaluate_retrieval(args.base_url, args.project_id, dataset, args.modes, args.k)
    print_markdown_table(summary, args.k)

    out = {"k": args.k, "project_id": args.project_id, "retrieval": summary}
    if args.with_ragas:
        ragas_scores = run_ragas(args.base_url, args.project_id, dataset, args.ragas_mode, args.k)
        if ragas_scores is not None:
            out["ragas"] = ragas_scores
            print("\nRagas scores:", ragas_scores)

    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
