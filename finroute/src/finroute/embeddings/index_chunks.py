"""Embed the chunking pipeline's JSONL output and persist it in Qdrant.

Example (after Docker Desktop is running, from the finroute/ directory):
    docker compose up -d
    python -m finroute.embeddings.index_chunks --recreate
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finroute.core.config import PROJECT_ROOT
from finroute.embeddings.embeddings import Embedder
from finroute.embeddings.vector_store import QdrantChunkStore


ROOT = PROJECT_ROOT
_LOCAL_CHUNKS = ROOT / "contextual retrieval" / "chunked" / "dataset_b.contextualized.jsonl"
_REPO_CHUNKS = ROOT.parent / "contextual retrieval" / "chunked" / "dataset_b.contextualized.jsonl"
DEFAULT_CHUNKS = _LOCAL_CHUNKS if _LOCAL_CHUNKS.exists() else _REPO_CHUNKS


def batches(items: list[dict], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def load_records(path: Path) -> list[dict]:
    import json

    records: list[dict] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Chunk record at line {line_number} must be an object")
            records.append(record)
    if not records:
        raise ValueError(f"No chunk records found in {path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed FinRoute chunks and persist them in Qdrant")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS, help="Baseline or contextualized chunk JSONL")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--qdrant-api-key", default=None)
    parser.add_argument("--collection", default="finroute_chunks")
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--upsert-batch-size", type=int, default=64)
    parser.add_argument("--qdrant-timeout", type=float, default=120.0, help="Qdrant request timeout in seconds")
    parser.add_argument("--original-text", action="store_true", help="Embed original_text rather than contextualized_text")
    parser.add_argument("--recreate", action="store_true", help="Delete and rebuild the target collection")
    args = parser.parse_args()
    if args.batch_size < 1 or args.upsert_batch_size < 1 or args.qdrant_timeout <= 0:
        parser.error("batch sizes and qdrant timeout must be positive")
    if not args.chunks.is_file():
        parser.error(f"Chunk file does not exist: {args.chunks}")

    records = load_records(args.chunks)
    text_field = "original_text" if args.original_text else "contextualized_text"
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

    written = 0
    for number, record_batch in enumerate(batches(records, args.upsert_batch_size), 1):
        chunk_batch = embedder.embed_chunk_records(record_batch, text_field=text_field)
        if number == 1:
            store.ensure_collection(len(chunk_batch[0].dense), recreate=args.recreate)
        written += store.upsert(chunk_batch)
        print(f"Indexed {written}/{len(records)} chunks")

    stored = store.count()
    if stored != len(records):
        raise RuntimeError(f"Index verification failed: expected {len(records)} points, found {stored}")
    print(f"Done. {stored} chunks saved to Qdrant collection '{args.collection}'.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
