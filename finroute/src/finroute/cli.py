"""Unified CLI entry point for FinRoute."""

from __future__ import annotations

import argparse
import json

from finroute.core.registry import list_registered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="finroute", description="FinRoute modular CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Run PDF ingestion pipeline on finroute/data/documents")
    eval_p = sub.add_parser("eval-ingestion", help="Compare extracted JSONs against ground truth")
    eval_p.add_argument("--xlsx", action="store_true", help="Also export Excel workbooks")
    sub.add_parser("plugins", help="List registered prototype components")

    args = parser.parse_args(argv)
    if args.command == "ingest":
        from finroute.ingestion.pipeline import main as ingest_main

        return ingest_main()
    if args.command == "eval-ingestion":
        from finroute.evaluation.ingestion_eval import main as eval_main

        return eval_main(["--xlsx"] if args.xlsx else [])
    if args.command == "plugins":
        print(json.dumps(list_registered(), indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
