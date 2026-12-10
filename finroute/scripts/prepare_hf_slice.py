"""Convert Hugging Face retrieval-router financial datasets into FinRoute chunks & queries.

Usage (smoke test: 50 queries + up to 200 pages from FinReport):
    python scripts/prepare_hf_slice.py --datasets finreport --max-queries 50 --max-pages 200

Usage (full FinReport):
    python scripts/prepare_hf_slice.py --datasets finreport --max-queries 0 --max-pages 0
"""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

from datasets import concatenate_datasets, load_dataset

try:
    from finroute.core.schemas import make_page_id
except ImportError:
    def make_page_id(source: str, page_no: int) -> str:
        normalized = source.replace("\\", "/").removesuffix(".json").removesuffix(".pdf")
        return f"{normalized}/page_{int(page_no)}.pdf"


HF_FINANCIAL_DATASETS = {
    "finreport": "emrekuruu/FinReport",
    "finslides": "emrekuruu/FinSlides",
    "finqa": "emrekuruu/FinQA",
    "convfinqa": "emrekuruu/ConvFinQA",
    "vqaonbd": "emrekuruu/VQAonBD",
    "tatdqa": "emrekuruu/TATDQA",
}


def load_all_splits(hf_id: str):
    ds_dict = load_dataset(hf_id)
    splits = [ds_dict[k] for k in ds_dict.keys()]
    return concatenate_datasets(splits) if len(splits) > 1 else splits[0]


def build_slice(
    dataset_names: list[str],
    max_queries: int,
    max_pages: int,
    out_dir: Path,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = out_dir / "chunks.jsonl"
    queries_path = out_dir / "queries.json"

    all_pages: OrderedDict[str, dict] = OrderedDict()
    all_queries: OrderedDict[str, dict] = OrderedDict()

    for slug in dataset_names:
        if slug not in HF_FINANCIAL_DATASETS:
            raise ValueError(f"Unknown dataset '{slug}'. Choose from: {list(HF_FINANCIAL_DATASETS)}")
        hf_id = HF_FINANCIAL_DATASETS[slug]
        print(f"Loading {hf_id} ({slug})...")
        ds = load_all_splits(hf_id)
        keep_cols = [c for c in ("image_filename", "text", "query") if c in ds.column_names]
        ds = ds.select_columns(keep_cols)

        slug_pages: OrderedDict[str, str] = OrderedDict()
        slug_queries: OrderedDict[str, list[str]] = OrderedDict()

        for row in ds:
            fname = row.get("image_filename")
            text = row.get("text")
            query = row.get("query")

            if fname and isinstance(text, str) and text.strip():
                if fname not in slug_pages:
                    slug_pages[fname] = text.strip()

            if query and isinstance(query, str) and query.strip() and fname:
                q_clean = query.strip()
                slug_queries.setdefault(q_clean, [])
                if fname not in slug_queries[q_clean]:
                    slug_queries[q_clean].append(fname)

        # Keep only queries whose gold page(s) have non-empty text
        valid_queries = [
            (q, [f for f in fnames if f in slug_pages])
            for q, fnames in slug_queries.items()
        ]
        valid_queries = [(q, fnames) for q, fnames in valid_queries if fnames]

        if max_queries > 0:
            valid_queries = valid_queries[:max_queries]

        # Ensure all gold pages for selected queries are included first
        selected_fnames: OrderedDict[str, str] = OrderedDict()
        for _, fnames in valid_queries:
            for f in fnames:
                selected_fnames[f] = slug_pages[f]

        # Fill remaining budget with distractor pages
        for f, txt in slug_pages.items():
            if max_pages > 0 and len(selected_fnames) >= max_pages:
                break
            if f not in selected_fnames:
                selected_fnames[f] = txt

        for idx, (fname, txt) in enumerate(selected_fnames.items(), 1):
            source = f"hf_{slug}/{fname}"
            doc_id = str(fname).split("_")[0] or f"{slug}_doc_{idx}"
            chunk_id = f"hf_{slug}__{fname}"
            all_pages[chunk_id] = {
                "document_id": f"{slug}__{doc_id}",
                "chunk_id": chunk_id,
                "language": "en",
                "original_text": txt,
                "metadata": {
                    "source": source,
                    "page_numbers": [1],
                    "document": {"title": doc_id, "category": slug},
                },
            }

        for q_idx, (q_text, fnames) in enumerate(valid_queries, 1):
            if q_text in all_queries:
                continue
            gold_sources = [f"hf_{slug}/{f}" for f in fnames]
            gold_page_ids = [make_page_id(src, 1) for src in gold_sources]
            all_queries[q_text] = {
                "id": f"{slug}_{q_idx:05d}",
                "category": slug,
                "query": q_text,
                "gold_sources": gold_sources,
                "gold_page_ids": gold_page_ids,
            }

        print(
            f"  -> {slug}: {len(valid_queries)} queries, "
            f"{len(selected_fnames)} pages selected (from {len(slug_pages)} available)"
        )

    with chunks_path.open("w", encoding="utf-8") as f:
        for record in all_pages.values():
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    queries_path.write_text(
        json.dumps(list(all_queries.values()), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved {len(all_pages)} chunks to {chunks_path}")
    print(f"Saved {len(all_queries)} queries to {queries_path}")
    return chunks_path, queries_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["finreport"],
        help=f"Dataset slugs from {list(HF_FINANCIAL_DATASETS)}",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=50,
        help="Max queries per dataset (0 = all)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=200,
        help="Max pages per dataset including gold pages (0 = all)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/hf_test"),
        help="Output directory inside finroute/",
    )
    args = parser.parse_args()
    build_slice(args.datasets, args.max_queries, args.max_pages, args.out_dir)


if __name__ == "__main__":
    main()

