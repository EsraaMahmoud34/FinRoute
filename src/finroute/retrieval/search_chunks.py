"""Search the Qdrant chunk collection with a BGE-M3 query embedding.

Example:
    python -m finroute.retrieval.search_chunks "ما هي شروط ترخيص البنوك في مصر؟" --device cuda
"""
from __future__ import annotations

import argparse
import json
from typing import Any

from finroute.embeddings.bge_m3 import Embedder
from finroute.stores.vector_store import QdrantChunkStore
from finroute.core.config import QDRANT_URL, QDRANT_COLLECTION


def display_text(value: Any, maximum: int) -> str:
    """Return text suitable for terminal output without splitting Unicode."""
    text = str(value or "").strip()
    if len(text) <= maximum:
        return text
    return text[:maximum].rstrip() + "…"


def main() -> None:
    parser = argparse.ArgumentParser(description="Search indexed FinRoute chunks with BGE-M3")
    parser.add_argument("query", help="Arabic or English search question")
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    parser.add_argument("--qdrant-api-key", default=None)
    parser.add_argument("--collection", default=QDRANT_COLLECTION)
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
    matches = store.search(embedder.encode_single(args.query).dense, limit=args.limit)

    if args.json:
        print(json.dumps({"query": args.query, "results": matches}, ensure_ascii=False, indent=2))
        return

    if not matches:
        print("No matching chunks found.")
        return
    print(f"Top {len(matches)} results for: {args.query}\n")
    for rank, match in enumerate(matches, 1):
        payload = match["payload"]
        pages = ", ".join(str(page) for page in payload.get("page_numbers", [])) or "unknown"
        print(f"#{rank}  score={match['score']:.4f}")
        print(f"{payload.get('title') or 'Untitled'} | {payload.get('source') or 'unknown source'} | pages: {pages}")
        print(display_text(payload.get("original_text"), args.max_chars))
        print()


if __name__ == "__main__":
    main()
