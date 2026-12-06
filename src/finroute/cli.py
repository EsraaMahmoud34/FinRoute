"""Embed the chunking pipeline's JSONL output and persist it in Qdrant.

Example (after Docker Desktop is running):
    docker compose up -d
    finroute index --recreate
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path



from finroute.core.config import PROJECT_ROOT as ROOT, QDRANT_URL, QDRANT_COLLECTION
DEFAULT_CHUNKS = ROOT / "contextual retrieval" / "chunked" / "dataset_b.contextualized.jsonl"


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


def index_main() -> None:
    from finroute.embeddings.bge_m3 import Embedder
    from finroute.stores.vector_store import QdrantChunkStore

    parser = argparse.ArgumentParser(description="Embed FinRoute chunks and persist them in Qdrant")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS, help="Baseline or contextualized chunk JSONL")
    parser.add_argument("--qdrant-url", default=QDRANT_URL)
    parser.add_argument("--qdrant-api-key", default=None)
    parser.add_argument("--collection", default=QDRANT_COLLECTION)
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


COMMANDS = {
    "ingest": ("finroute.ingestion.pipeline", "main"),
    "chunk": ("finroute.chunking.master", "main"),
    "index": ("finroute.cli", "index_main"),
    "eval": ("finroute.evaluation.ingestion_eval", "main"),
    "search": ("finroute.retrieval.search_chunks", "main"),
    "contextualize": ("finroute.chunking.codex_contexts", "main"),
    "compare-chunkers": ("finroute.evaluation.chunking_eval", "main"),
}


def main():
    """Dispatch existing command parsers without loading unrelated backends."""
    import importlib
    import sys

    parser = argparse.ArgumentParser(prog="finroute", description="FinRoute document processing and retrieval")
    parser.add_argument("command", choices=[*COMMANDS, "serve"])
    args = parser.parse_args(sys.argv[1:2])
    if args.command == "serve":
        parser.error("The API service is not implemented in this repository yet.")
    if args.command == "ingest":
        argparse.ArgumentParser(
            prog="finroute ingest",
            description="Run the existing ingestion pipeline with finroute.core.config settings.",
        ).parse_args(sys.argv[2:])
    module, function = COMMANDS[args.command]
    saved = sys.argv
    try:
        sys.argv = [f"finroute {args.command}", *saved[2:]]
        return getattr(importlib.import_module(module), function)()
    finally:
        sys.argv = saved


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    raise SystemExit(main())
