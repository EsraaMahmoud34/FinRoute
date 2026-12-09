"""Embed chunks and persist them in Qdrant.

The CLI entry ``finroute index`` and ``python -m finroute.stores.index_chunks``
both call the indexer in ``finroute.embeddings.index_chunks``.
"""
from finroute.embeddings.index_chunks import batches, build_records, load_records, main

__all__ = ["batches", "build_records", "load_records", "main"]


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
