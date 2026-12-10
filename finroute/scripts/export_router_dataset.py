"""Convert FinRoute eval-retrieval per_query.jsonl into RetrievalRouter training Excel.

Usage:
    python scripts/export_router_dataset.py
    python scripts/export_router_dataset.py --per-query runs/<run_id>/per_query.jsonl --output data/hf_test/financial_3arms.xlsx
"""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import pandas as pd

STRATEGY_TO_ARM = {
    "dense": "DENSE",
    "bm25": "BM25",
    "hybrid": "HYBRID",
}


def find_latest_per_query(runs_dir: Path) -> Path:
    candidates = sorted(runs_dir.glob("*__retrieval_eval/per_query.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"No per_query.jsonl found under {runs_dir}")
    return candidates[-1]


def export_excel(per_query_path: Path, output_path: Path) -> pd.DataFrame:
    rows_by_qid: OrderedDict[str, dict] = OrderedDict()

    with per_query_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            qid = str(rec["query_id"])
            strat = rec["strategy"]
            if strat not in STRATEGY_TO_ARM:
                continue
            arm = STRATEGY_TO_ARM[strat]
            m = rec["metrics"]

            if qid not in rows_by_qid:
                rows_by_qid[qid] = {
                    "query": rec["query"],
                    "DATASET": rec.get("category", "finreport"),
                }

            rows_by_qid[qid][f"{arm}_ndcg"] = float(m["ndcg_at_5"])
            rows_by_qid[qid][f"{arm}_mrr"] = float(m["mrr"])
            rows_by_qid[qid][f"{arm}_recall"] = float(m["recall_at_5"])
            rows_by_qid[qid][f"{arm}_latency"] = float(m["total_ms"]) / 1000.0

    df = pd.DataFrame(list(rows_by_qid.values()))
    required_arms = list(STRATEGY_TO_ARM.values())
    missing_rows = df[[f"{a}_ndcg" for a in required_arms]].isna().any(axis=1)
    if missing_rows.any():
        print(f"Warning: dropping {int(missing_rows.sum())} incomplete queries missing an arm.")
        df = df[~missing_rows].reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(output_path, index=False)
    print(f"Exported {len(df)} queries from {per_query_path} -> {output_path}")
    print("\nArm summary (mean):")
    for arm in required_arms:
        print(
            f"  {arm:<7} | nDCG@5={df[f'{arm}_ndcg'].mean():.4f} "
            f"| MRR={df[f'{arm}_mrr'].mean():.4f} "
            f"| Recall@5={df[f'{arm}_recall'].mean():.4f} "
            f"| Latency={df[f'{arm}_latency'].mean():.4f}s"
        )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--per-query",
        type=Path,
        default=None,
        help="Path to per_query.jsonl (defaults to latest under runs/)",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="Runs directory to search when --per-query is omitted",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/hf_test/financial_3arms.xlsx"),
        help="Output Excel path for RetrievalRouter training",
    )
    args = parser.parse_args()
    pq_path = args.per_query or find_latest_per_query(args.runs_dir)
    export_excel(pq_path, args.output)


if __name__ == "__main__":
    main()
