"""Build and persist the FinRoute BM25 lexical index from chunk JSONL."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

from finroute.core.config import BM25_INDEX_DIR, PROJECT_ROOT, RETRIEVAL_CONFIG
from finroute.stores.bm25_store import BM25ChunkStore

DEFAULT_CHUNKS = PROJECT_ROOT / "contextual retrieval" / "chunked" / "dataset_b.contextualized.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and save a FinRoute BM25 lexical index")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS, help="Baseline or contextualized chunk JSONL")
    parser.add_argument("--index-dir", type=Path, default=BM25_INDEX_DIR, help="Parent directory for BM25 indexes")
    parser.add_argument(
        "--index-name",
        default=str(RETRIEVAL_CONFIG.get("bm25_index_name", "finroute_chunks")),
        help="Name of the BM25 index subdirectory",
    )
    parser.add_argument(
        "--original-text",
        action="store_true",
        help="Index original_text rather than contextualized_text",
    )
    parser.add_argument("--k1", type=float, default=1.5, help="BM25Okapi k1 parameter")
    parser.add_argument("--b", type=float, default=0.75, help="BM25Okapi b parameter")
    parser.add_argument("--recreate", action="store_true", help="Overwrite an existing BM25 index directory")
    args = parser.parse_args()

    if not args.chunks.is_file():
        parser.error(f"Chunk file does not exist: {args.chunks}")
    if args.k1 <= 0 or not (0.0 <= args.b <= 1.0):
        parser.error("BM25 requires --k1 > 0 and 0 <= --b <= 1")

    target_dir = args.index_dir / args.index_name
    index_file = target_dir / BM25ChunkStore.INDEX_FILENAME
    if index_file.exists() and not args.recreate:
        print(
            f"BM25 index already exists at '{target_dir}'. "
            "Pass --recreate to rebuild and overwrite it."
        )
        return
    if target_dir.exists() and args.recreate:
        shutil.rmtree(target_dir)

    text_field = "original_text" if args.original_text else "contextualized_text"
    t0 = time.perf_counter()
    store = BM25ChunkStore.build_from_jsonl(
        args.chunks,
        text_field=text_field,
        k1=args.k1,
        b=args.b,
    )
    manifest = store.save(target_dir)
    elapsed_s = time.perf_counter() - t0

    reloaded = BM25ChunkStore.load(target_dir)
    if reloaded.count() != store.count():
        raise RuntimeError(
            f"BM25 verification failed: expected {store.count()} chunks, found {reloaded.count()}"
        )

    size_mb = manifest["index_bytes"] / (1024 * 1024)
    print(
        f"Done. {reloaded.count()} chunks saved to BM25 index '{target_dir}' "
        f"(vocab={manifest['vocab_size']}, field={text_field}, "
        f"size={size_mb:.2f} MB, time={elapsed_s:.2f}s)."
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
