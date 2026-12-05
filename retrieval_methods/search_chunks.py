"""Search the Qdrant chunk collection with a BGE-M3 query embedding.

Example:
    python -m retrieval_methods.search_chunks "ما هي شروط ترخيص البنوك في مصر؟" --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval_methods.dense_retrieval import DenseRetriever
from embedding.embeddings import Embedder
from embedding.vector_store import QdrantChunkStore


def display_text(value: Any, maximum: int) -> str:
    """Return text suitable for terminal output without splitting Unicode."""
    text = str(value or "").strip()
    if len(text) <= maximum:
        return text
    return text[:maximum].rstrip() + "…"


def main() -> None:
    parser = argparse.ArgumentParser(description="Search indexed FinRoute chunks with BGE-M3")
    parser.add_argument("query", help="Arabic or English search question")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--qdrant-api-key", default=None)
    parser.add_argument("--collection", default="finroute_chunks")
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--qdrant-timeout", type=float, default=120.0)
    parser.add_argument("--max-chars", type=int, default=1000, help="Characters of original text to print per result")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable results, including complete payloads")
    args = parser.parse_args()
    if not args.query.strip():
        parser.error("query must not be empty")
    if args.batch_size < 1 or args.limit < 1 or args.max_chars < 1 or args.qdrant_timeout <= 0:
        parser.error("batch size, limit, max chars, and qdrant timeout must be positive")

    embedder = Embedder(
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
        return_sparse=False,
        return_colbert=False,
    )
    store = QdrantChunkStore(
        args.qdrant_url,
        args.collection,
        args.qdrant_api_key,
        timeout_seconds=args.qdrant_timeout,
    )
    hits = DenseRetriever(embedder, store).retrieve(args.query, limit=args.limit)

    if args.json:
        print(json.dumps({"query": args.query, "results": [hit.to_dict() for hit in hits]}, ensure_ascii=False, indent=2))
        return

    if not hits:
        print("No matching chunks found.")
        return
    print(f"Top {len(hits)} results for: {args.query}\n")
    for hit in hits:
        pages = ", ".join(str(page) for page in hit.page_numbers) or "unknown"
        print(f"#{hit.rank}  score={hit.score:.4f}")
        print(f"{hit.title or 'Untitled'} | document_id: {hit.document_id} |{hit.source or 'unknown source'} | pages: {pages}")
        print(display_text(hit.original_text, args.max_chars))
        print()


if __name__ == "__main__":
    main()
