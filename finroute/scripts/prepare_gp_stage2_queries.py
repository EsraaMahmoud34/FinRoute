"""Convert GP Excel/JSON queries into FinRoute retrieval_eval benchmark JSON for Stage 2.

Usage:
    python scripts/prepare_gp_stage2_queries.py \
      --input "C:\retrival router\proof of concept\my_data_queries\data_converted.xlsx" \
      --chunks "../contextual retrieval/chunked/dataset_structure_aware.baseline.jsonl" \
      --output "data/benchmarks/gp_stage2_queries.json"
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, OrderedDict
from pathlib import Path

import pandas as pd

from finroute.core.schemas import make_page_id


def normalize_page_id(pid: str) -> str:
    """Fix Markdown underscore->asterisk typos and align Monetary Policy Inflation prefix."""
    pid = str(pid).strip().replace("\\", "/")
    if "64" in pid and "Updated" in pid:
        page = pid.rsplit("/", 1)[1]
        pid = f"Monetary Policy Inflation/Arabic/___¬___¯ 64 _±____ 4 - Updated/{page}"
    elif "Monetary Policy Inflation/Arabic/" in pid and "*" in pid and "2025" in pid:
        page = pid.rsplit("/", 1)[1]
        pid = f"Monetary Policy Inflation/Arabic/_____±___± _§___§_³_____±_§_± _§_____§____ - ___§_±_³ 2025/{page}"
    if pid.startswith("Monetary Policy Inflation/"):
        pid = "finroute/data/extracted_json/" + pid
    return pid


def to_stratified_category(dataset_tag: str, page_id: str, language: str) -> str:
    """Group into >=150-query categories so prepare_data.py's 10% split never produces 0."""
    tag = str(dataset_tag or "").lower()
    if tag.startswith("circulars") or page_id.startswith("Circulars/"):
        return "circulars"
    if tag.startswith("inflation_ar") or ("Monetary Policy Inflation/Arabic/" in page_id) or language == "ar":
        return "inflation_ar"
    return "inflation_en"


def load_chunk_page_ids(chunks_path: Path) -> set[str]:
    page_ids: set[str] = set()
    with chunks_path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            src = rec["metadata"].get("source", "")
            for p in rec["metadata"].get("page_numbers", []):
                page_ids.add(make_page_id(src, p))
    return page_ids


def convert(input_path: Path, chunks_path: Path, output_path: Path) -> list[dict]:
    if input_path.suffix.lower() == ".xlsx":
        rows = pd.read_excel(input_path).to_dict(orient="records")
    else:
        rows = json.loads(input_path.read_text(encoding="utf-8-sig"))

    chunk_page_ids = load_chunk_page_ids(chunks_path) if chunks_path.is_file() else set()

    grouped: OrderedDict[str, dict] = OrderedDict()
    for row in rows:
        q = str(row["query"]).strip()
        if not q:
            continue
        fixed_pid = normalize_page_id(row["page_id"])
        source = fixed_pid.rsplit("/page_", 1)[0] + ".json"
        lang = str(row.get("language", "en")).strip()
        qtype = str(row.get("query_type", "")).strip()
        dtag = str(row.get("dataset_tag", "")).strip()
        cat = to_stratified_category(dtag, fixed_pid, lang)

        if q not in grouped:
            grouped[q] = {
                "id": f"gp_{len(grouped) + 1:05d}",
                "category": cat,
                "query": q,
                "language": lang,
                "query_type": qtype,
                "dataset_tag": dtag,
                "gold_sources": [],
                "gold_page_ids": [],
            }
        if source not in grouped[q]["gold_sources"]:
            grouped[q]["gold_sources"].append(source)
        if fixed_pid not in grouped[q]["gold_page_ids"]:
            grouped[q]["gold_page_ids"].append(fixed_pid)

    records = list(grouped.values())
    if chunk_page_ids:
        missing = [
            r for r in records
            if not any(pid in chunk_page_ids for pid in r["gold_page_ids"])
        ]
        print(f"Verified against {chunks_path.name}: {len(records) - len(missing)}/{len(records)} matched, {len(missing)} missing")
        if missing:
            raise ValueError(f"Unmatched page_ids found, e.g.: {missing[:3]}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(records)} queries -> {output_path}")
    print("Categories:", dict(Counter(r["category"] for r in records)))
    print("Languages:", dict(Counter(r["language"] for r in records)))
    print("Query types:", dict(Counter(r["query_type"] for r in records)))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("../contextual retrieval/chunked/dataset_structure_aware.baseline.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/benchmarks/gp_stage2_queries.json"),
    )
    args = parser.parse_args()
    convert(args.input, args.chunks, args.output)


if __name__ == "__main__":
    main()
