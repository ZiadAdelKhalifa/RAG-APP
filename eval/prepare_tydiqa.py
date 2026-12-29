#!/usr/bin/env python3
"""Download a compact Arabic subset of TyDi QA (secondary_task / goldp validation).

Outputs:
  eval/tydiqa_ar_corpus.txt   -> Upload & index into a fresh project_id
  eval/tydiqa_ar_golden.json  -> Pass to eval/evaluate.py --dataset eval/tydiqa_ar_golden.json
"""
import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows"


def fetch_arabic_rows(target: int, page_size: int = 100) -> list[dict]:
    collected = []
    offset = 0
    while len(collected) < target:
        params = urllib.parse.urlencode({
            "dataset": "google-research-datasets/tydiqa",
            "config": "secondary_task",
            "split": "validation",
            "offset": offset,
            "length": page_size,
        })
        with urllib.request.urlopen(f"{API}?{params}", timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("rows", [])
        if not rows:
            break
        for entry in rows:
            r = entry.get("row", {})
            if str(r.get("id", "")).startswith("arabic-"):
                ans_list = (r.get("answers") or {}).get("text") or []
                if ans_list and r.get("context") and r.get("question"):
                    collected.append({
                        "id": r["id"],
                        "question": r["question"].strip(),
                        "context": r["context"].strip(),
                        "reference_answer": ans_list[0].strip(),
                    })
                    if len(collected) >= target:
                        break
        offset += len(rows)
    return collected


def main():
    parser = argparse.ArgumentParser(description="Fetch a compact TyDi QA Arabic eval subset.")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--out-dir", default=str(Path(__file__).parent))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = fetch_arabic_rows(args.limit)

    corpus = "\n\n---\n\n".join(dict.fromkeys(i["context"] for i in items))
    (out_dir / "tydiqa_ar_corpus.txt").write_text(corpus, encoding="utf-8")

    golden = [
        {
            "question": i["question"],
            "expected_substrings": [i["reference_answer"]],
            "reference_answer": i["reference_answer"],
        }
        for i in items
    ]
    (out_dir / "tydiqa_ar_golden.json").write_text(
        json.dumps(golden, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(golden)} Arabic TyDi QA items to {out_dir}")


if __name__ == "__main__":
    main()
