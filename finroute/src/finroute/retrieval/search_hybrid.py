"""Multi-mode search CLI for BM25, Dense, and Hybrid RRF retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from finroute.core.config import (
    BM25_INDEX_DIR,
    QDRANT_COLLECTION,
    QDRANT_TIMEOUT_SECONDS,
    QDRANT_URL,
    RETRIEVAL_CONFIG,
)
from finroute.core.schemas import RetrievalFilters, RetrievalRequest, RetrievedItem
from finroute.retrieval.service import RetrievalEngine


def display_text(value: Any, maximum: int) -> str:
    """Return text suitable for terminal output without splitting Unicode."""
    text = str(value or "").strip()
    if len(text) <= maximum:
        return text
    return text[:maximum].rstrip() + "…"


def _item_to_json_match(item: RetrievedItem) -> dict[str, Any]:
    return {
        "score": item.score,
        "chunk_id": item.chunk_id,
        "document_id": item.document_id,
        "source": item.source,
        "title": item.title,
        "page_numbers": item.page_numbers,
        "page_ids": item.page_ids,
        "retrieval_method": item.retrieval_method,
        "channel_scores": item.channel_scores,
        "channel_ranks": item.channel_ranks,
        "original_text": item.original_text,
        "metadata": item.metadata,
    }


def main(argv: list[str] | None = None) -> None:
    default_bm25_dir = BM25_INDEX_DIR / str(RETRIEVAL_CONFIG.get("bm25_index_name", "finroute_chunks"))
    parser = argparse.ArgumentParser(description="Search FinRoute chunks using bm25, dense, or hybrid RRF")
    parser.add_argument("query", help="Arabic or English search question")
    parser.add_argument("--mode", choices=("bm25", "dense", "hybrid"), default="hybrid", help="Retrieval mode")
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    parser.add_argument("--qdrant-api-key", default=None)
    parser.add_argument("--collection", default=QDRANT_COLLECTION)
    parser.add_argument("--bm25-index", type=Path, default=default_bm25_dir)
    parser.add_argument("--model", default=str(RETRIEVAL_CONFIG.get("embedding_model", "BAAI/bge-m3")))
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--bm25-k", type=int, default=int(RETRIEVAL_CONFIG.get("bm25_top_k", 20)))
    parser.add_argument("--dense-k", type=int, default=int(RETRIEVAL_CONFIG.get("dense_top_k", 20)))
    parser.add_argument("--rrf-k", type=int, default=int(RETRIEVAL_CONFIG.get("rrf_k", 60)))
    parser.add_argument("--bm25-weight", type=float, default=float(RETRIEVAL_CONFIG.get("bm25_weight", 1.0)))
    parser.add_argument("--dense-weight", type=float, default=float(RETRIEVAL_CONFIG.get("dense_weight", 1.0)))
    parser.add_argument("--language", choices=("ar", "en"), default=None, help="Filter chunks by language")
    parser.add_argument("--document-id", default=None, help="Filter chunks by document_id")
    parser.add_argument("--qdrant-timeout", type=float, default=QDRANT_TIMEOUT_SECONDS)
    parser.add_argument("--max-chars", type=int, default=1000)
    parser.add_argument("--diagnostics", action="store_true", help="Print latency and router diagnostics")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args(argv)

    if not args.query.strip():
        parser.error("query must not be empty")
    if (
        args.batch_size < 1
        or args.limit < 1
        or args.bm25_k < 1
        or args.dense_k < 1
        or args.rrf_k < 1
        or args.max_chars < 1
        or args.qdrant_timeout <= 0
    ):
        parser.error("batch size, limits, rrf-k, max chars, and qdrant timeout must be positive")
    if args.bm25_weight < 0 or args.dense_weight < 0:
        parser.error("weights must be non-negative")

    filters = None
    if args.language or args.document_id:
        filters = RetrievalFilters(
            languages=[args.language] if args.language else None,
            document_ids=[args.document_id] if args.document_id else None,
        )

    engine = RetrievalEngine(
        bm25_index_dir=args.bm25_index,
        qdrant_url=args.qdrant_url,
        collection=args.collection,
        qdrant_api_key=args.qdrant_api_key,
        qdrant_timeout=args.qdrant_timeout,
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
    )
    request = RetrievalRequest(
        query=args.query,
        strategy=args.mode,
        limit=args.limit,
        bm25_top_k=args.bm25_k,
        dense_top_k=args.dense_k,
        rrf_k=args.rrf_k,
        bm25_weight=args.bm25_weight,
        dense_weight=args.dense_weight,
        filters=filters,
    )
    response = engine.retrieve(request)

    if args.json:
        output = {
            "query": args.query,
            "strategy": response.strategy,
            "results": [_item_to_json_match(item) for item in response.items],
            "diagnostics": response.diagnostics.model_dump(),
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return

    if not response.items:
        print("No matching chunks found.")
    else:
        print(f"Top {len(response.items)} [{response.strategy}] results for: {args.query}\n")
        for rank, item in enumerate(response.items, 1):
            pages = ", ".join(str(page) for page in item.page_numbers) or "unknown"
            ch_info = ""
            if item.channel_ranks and response.strategy == "hybrid":
                parts = [
                    f"{ch}=#{item.channel_ranks[ch]}({item.channel_scores[ch]:.4f})"
                    for ch in ("bm25", "dense")
                    if ch in item.channel_ranks
                ]
                if parts:
                    ch_info = "  [" + ", ".join(parts) + "]"
            print(f"#{rank}  score={item.score:.4f}{ch_info}")
            print(f"{item.title or 'Untitled'} | {item.source or 'unknown source'} | pages: {pages}")
            print(display_text(item.original_text, args.max_chars))
            print()

    if args.diagnostics:
        d = response.diagnostics
        print("--- Diagnostics ---")
        print(
            f"strategy={d.strategy} lang={d.query_language} device={d.device} "
            f"total_ms={d.total_ms:.2f} (bm25={d.bm25_ms:.2f}, dense={d.dense_ms:.2f}, fusion={d.fusion_ms:.2f})"
        )
        print(
            f"candidates(bm25={d.bm25_candidates}, dense={d.dense_candidates}) "
            f"bm25_margin={d.bm25_score_margin} dense_margin={d.dense_score_margin} "
            f"overlap={d.sparse_dense_overlap_count} jaccard={d.sparse_dense_jaccard}"
        )


if __name__ == "__main__":
    main()
