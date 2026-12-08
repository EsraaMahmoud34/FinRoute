"""Embed chunks from ``finroute.chunking`` and persist them in Qdrant.

By default this loads parsed documents and builds records with the chunkers in
``finroute.chunking`` (structure-aware token chunks from ``master.chunk``).
Pass ``--chunks`` only to embed an existing JSONL file instead.

Example (after Docker Desktop is running, from the finroute/ directory):
    docker compose up -d
    python -m finroute.embeddings.index_chunks --recreate
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finroute.core.config import OUTPUT_DIR, PROJECT_ROOT
from finroute.embeddings.embeddings import Embedder
from finroute.embeddings.vector_store import QdrantChunkStore


CHUNKERS = ("structure_aware", "characters", "recursive", "sentence", "fixed_character")
_STRATEGY_RANGES = {
    "recursive": "recursive_ranges",
    "sentence": "sentence_ranges",
    "fixed_character": "fixed_character_ranges",
}


def chunking_config() -> dict[str, Any]:
    """Load the chunking corpus config shared with ``finroute chunk``."""
    path = PROJECT_ROOT / "configs" / "contextual" / "extracted_json.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return data if isinstance(data, dict) else {}


def batches(items: list[dict], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    seen_ids: set[str] = set()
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
            chunk_id = record.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id:
                raise ValueError(f"Chunk record at line {line_number} has an invalid chunk_id")
            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id {chunk_id} at line {line_number} in {path}")
            seen_ids.add(chunk_id)
            records.append(record)
    if not records:
        raise ValueError(f"No chunk records found in {path}")
    return records


def sentencepiece_model(path: Path) -> Path | None:
    candidate = path / "sentencepiece.bpe.model" if path.is_dir() else path
    return candidate if candidate.is_file() else None


def cached_bge_m3_sentencepiece(cache_roots: list[Path] | None = None) -> Path | None:
    """Return the SentencePiece file from a local BAAI/bge-m3 Hugging Face snapshot."""
    if cache_roots is None:
        cache_roots = []
        for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
            value = os.environ.get(key)
            if value:
                cache_roots.append(Path(value))
        from finroute.core.config import PROJECT_ROOT

        cache_roots.append(PROJECT_ROOT.parent / "model_cache" / "hub")
        cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    for root in cache_roots:
        repo = root / "models--BAAI--bge-m3"
        ref = repo / "refs" / "main"
        if ref.is_file():
            snapshot = repo / "snapshots" / ref.read_text(encoding="utf-8").strip() / "sentencepiece.bpe.model"
            if snapshot.is_file():
                return snapshot
        snapshots = repo / "snapshots"
        if snapshots.is_dir():
            matches = sorted(snapshots.glob("*/sentencepiece.bpe.model"))
            if matches:
                return matches[-1]
    return None


def resolve_tokenizer_path(explicit: Path | None, *, cache_roots: list[Path] | None = None) -> Path:
    """Locate the BGE-M3 SentencePiece model used by ``finroute.chunking``.

    An explicit ``--tokenizer`` path wins. Otherwise the chunking config path is
    used when that file exists. The local Hugging Face snapshot of ``BAAI/bge-m3``
    is the fallback, because that is the model the indexer embeds with.
    """
    if explicit is not None:
        found = sentencepiece_model(explicit)
        if found is None:
            raise FileNotFoundError(
                f"SentencePiece model not found at {explicit}. "
                "Pass a directory or sentencepiece.bpe.model file, or use --chunker characters."
            )
        return found
    configured = chunking_config().get("tokenizer_dir")
    if configured:
        found = sentencepiece_model(Path(str(configured)))
        if found is not None:
            return found
    cached = cached_bge_m3_sentencepiece(cache_roots)
    if cached is not None:
        return cached
    raise FileNotFoundError(
        "SentencePiece model not found. Pass --tokenizer, "
        "or use --chunker characters."
    )


def bind_tokenizer(tokenizer: Any | None, tokenizer_path: Path | None) -> Any:
    """Attach the tokenizer ``master.chunk`` uses to count tokens."""
    from finroute.chunking import master

    if tokenizer is None:
        model = resolve_tokenizer_path(tokenizer_path)
        from finroute.chunking.chunking_strategies import BGETokenizer

        tokenizer = BGETokenizer(model)
    master.ENC = tokenizer
    master.count.cache_clear()
    return tokenizer


def build_records(
    input_dir: Path,
    *,
    chunker: str = "structure_aware",
    size: int | None = None,
    overlap: int | None = None,
    include: list[str] | None = None,
    tokenizer: Any | None = None,
    tokenizer_path: Path | None = None,
) -> list[dict]:
    """Chunk parsed FinRoute JSON with ``finroute.chunking`` and return records.

    ``structure_aware`` calls ``master.chunk``. ``characters`` calls
    ``make_chunks``. The other names call the matching range functions in
    ``chunking_strategies``.
    """
    if chunker not in CHUNKERS:
        raise ValueError(f"Unknown chunker {chunker!r}. Choose from: {', '.join(CHUNKERS)}")
    if not input_dir.is_dir():
        raise ValueError(f"Extracted JSON directory does not exist: {input_dir}")

    from finroute.chunking.chunking import digest, load_document, make_chunks

    patterns = include if include is not None else ["**/*.json"]
    paths = sorted({path for pattern in patterns for path in input_dir.glob(pattern) if path.is_file()})
    documents = []
    seen_content: set[str] = set()
    for path in paths:
        document = load_document(path, input_dir)
        if document is None:
            continue
        content_key = digest(re.sub(r"\s+", " ", document.content).strip())
        if content_key in seen_content:
            continue
        seen_content.add(content_key)
        documents.append(document)
    if not documents:
        raise ValueError(f"No parsed documents found in {input_dir}")

    if chunker == "characters":
        size = 1400 if size is None else size
        overlap = 200 if overlap is None else overlap
        if size < 1 or overlap < 0 or overlap >= size:
            raise ValueError("chunk size must be positive and 0 <= overlap < size")
        records = [row for document in documents for row in make_chunks(document, size, overlap)]
    elif chunker == "structure_aware":
        size = 512 if size is None else size
        overlap = 64 if overlap is None else overlap
        if size < 1 or overlap < 0 or overlap >= size:
            raise ValueError("chunk size must be positive and 0 <= overlap < size")
        from finroute.chunking import master

        bind_tokenizer(tokenizer, tokenizer_path)
        records = [row for document in documents for row in master.chunk(document, size, overlap)]
    else:
        from finroute.chunking import chunking_strategies as strategies

        active = bind_tokenizer(tokenizer, tokenizer_path)
        ranges = getattr(strategies, _STRATEGY_RANGES[chunker])
        records = [
            row
            for document in documents
            for row in strategies.make_records(document, chunker, ranges, active)
        ]

    seen_ids: set[str] = set()
    for record in records:
        chunk_id = record["chunk_id"]
        if chunk_id in seen_ids:
            raise ValueError(f"Chunking produced a duplicate chunk_id: {chunk_id}")
        seen_ids.add(chunk_id)
    if not records:
        raise ValueError(f"Chunking produced no records from {input_dir}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk FinRoute documents with finroute.chunking, embed them, and persist them in Qdrant")
    parser.add_argument("--chunks", type=Path, default=None, help="Embed this JSONL instead of chunking extracted documents")
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR, help="Parsed FinRoute JSON directory")
    parser.add_argument("--include", action="append", default=None, help="Glob under --input, repeatable. Defaults to the chunking corpus config for the project extracted JSON directory")
    parser.add_argument("--chunker", choices=CHUNKERS, default="structure_aware")
    parser.add_argument("--size", type=int, default=None, help="Chunk size for structure_aware (tokens) or characters (characters)")
    parser.add_argument("--overlap", type=int, default=None, help="Overlap for structure_aware or characters")
    parser.add_argument("--tokenizer", type=Path, default=None, help="BGE-M3 SentencePiece directory or model file")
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

    if args.chunks is not None:
        if not args.chunks.is_file():
            parser.error(f"Chunk file does not exist: {args.chunks}")
        records = load_records(args.chunks)
    else:
        include = args.include
        if include is None and args.input.resolve() == Path(OUTPUT_DIR).resolve():
            configured = chunking_config().get("include")
            include = list(configured) if isinstance(configured, list) else None
        try:
            records = build_records(
                args.input,
                chunker=args.chunker,
                size=args.size,
                overlap=args.overlap,
                include=include,
                tokenizer_path=args.tokenizer,
            )
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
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
    if args.recreate and stored != len(records):
        raise RuntimeError(f"Index verification failed: expected {len(records)} points, found {stored}")
    if stored < len(records):
        raise RuntimeError(f"Index verification failed: expected at least {len(records)} points, found {stored}")
    print(f"Done. {stored} chunks saved to Qdrant collection '{args.collection}'.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
