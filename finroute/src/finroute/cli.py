"""Unified CLI entry point for FinRoute."""

from __future__ import annotations

import argparse
import json
import sys

from finroute.core.registry import list_registered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="finroute", description="FinRoute modular CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Run PDF ingestion pipeline on finroute/data/documents")
    sub.add_parser("eval-ingestion", help="Compare extracted JSONs against ground truth (forwards extra flags)")
    sub.add_parser("chunk", help="Run master chunking pipeline (forwards extra flags)")
    sub.add_parser("index", help="Embed and index chunks into Qdrant (forwards extra flags)")
    sub.add_parser("search", help="Search indexed chunks in Qdrant (forwards extra flags)")
    sub.add_parser("eval", help="Evaluate & compare retrievers and export Excel (forwards extra flags)")
    sub.add_parser("plugins", help="List registered prototype components")

    args, remaining = parser.parse_known_args(argv)
    if args.command == "ingest":
        from finroute.ingestion.pipeline import main as ingest_main

        return ingest_main()
    if args.command == "eval-ingestion":
        from finroute.evaluation.ingestion_eval import main as eval_main

        sys.argv = ["finroute-eval-ingestion", *remaining]
        eval_main()
        return 0
    if args.command == "chunk":
        from finroute.chunking.master import main as chunk_main

        sys.argv = ["finroute-chunk", *remaining]
        chunk_main()
        return 0
    if args.command == "index":
        from finroute.stores.index_chunks import main as index_main

        sys.argv = ["finroute-index", *remaining]
        index_main()
        return 0
    if args.command == "search":
        from finroute.retrieval.search_chunks import main as search_main

        sys.argv = ["finroute-search", *remaining]
        search_main()
        return 0
    if args.command == "eval":
        from finroute.evaluation.compare_retrievers import main as eval_ret_main

        return eval_ret_main(remaining)
    if args.command == "plugins":
        import finroute.retrieval  # noqa: F401

        print(json.dumps(list_registered(), indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
