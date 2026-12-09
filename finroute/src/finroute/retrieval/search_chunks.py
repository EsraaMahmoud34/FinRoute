"""Search the Qdrant chunk collection using the registered dense retriever.

Example:
    python -m finroute.cli search "ما هي شروط ترخيص البنوك في مصر؟" --device cuda
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import finroute.retrieval  # noqa: F401 - ensures dense retrievers register
from finroute.core.config import load_config
from finroute.core.registry import get
from finroute.core.schemas import RetrievedItem
from finroute.retrieval.loader import load_retriever_class_from_path


def display_text(value: Any, maximum: int) -> str:
    """Return text suitable for terminal output without splitting Unicode."""
    text = str(value or "").strip()
    if len(text) <= maximum:
        return text
    return text[:maximum].rstrip() + "…"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Search indexed FinRoute chunks with dense retrieval")
    parser.add_argument("query", help="Arabic or English search question")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML preset path")
    parser.add_argument(
        "--retriever-path",
        type=Path,
        default=None,
        help="Path to a retriever Python file (e.g. src/finroute/retrieval/dot/dense.py)",
    )
    parser.add_argument("--metric", choices=("cosine", "dot", "euclidean"), default="cosine")
    parser.add_argument("--qdrant-url", default=None)
    parser.add_argument("--qdrant-api-key", default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--qdrant-timeout", type=float, default=None)
    parser.add_argument("--score-threshold", type=float, default=None)
    parser.add_argument("--language", choices=("ar", "en"), default=None, help="Filter by chunk language")
    parser.add_argument("--document-id", default=None, help="Filter by document_id")
    parser.add_argument("--max-chars", type=int, default=1000, help="Characters of original text to print per result")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable RetrievedItem payloads")
    return parser


def resolve_search_config(args: argparse.Namespace) -> dict[str, Any]:
    """Merge base/preset YAML config with CLI flags."""
    overrides: dict[str, Any] = {}
    emb_ov: dict[str, Any] = {}
    if args.model is not None:
        emb_ov["model_name"] = args.model
    if args.device is not None:
        emb_ov["device"] = args.device
    if args.batch_size is not None:
        emb_ov["batch_size"] = args.batch_size
    if emb_ov:
        overrides["embedder"] = emb_ov

    qdrant_ov: dict[str, Any] = {}
    if args.qdrant_url is not None:
        qdrant_ov["url"] = args.qdrant_url
    if args.qdrant_api_key is not None:
        qdrant_ov["api_key"] = args.qdrant_api_key
    if args.collection is not None:
        qdrant_ov["collection"] = args.collection
    if args.qdrant_timeout is not None:
        qdrant_ov["timeout_seconds"] = args.qdrant_timeout
    if qdrant_ov:
        overrides["qdrant"] = qdrant_ov

    ret_ov: dict[str, Any] = {}
    if getattr(args, "retriever_path", None) is not None:
        ret_ov["retriever_path"] = str(args.retriever_path)
    if getattr(args, "metric", None) is not None:
        ret_ov["metric"] = args.metric
    if args.limit is not None:
        ret_ov["top_k"] = args.limit
    if args.score_threshold is not None:
        ret_ov["score_threshold"] = args.score_threshold
    if ret_ov:
        overrides["retrieval"] = ret_ov

    return load_config(args.config, overrides=overrides)


def format_results(query: str, items: list[RetrievedItem], *, max_chars: int = 1000, as_json: bool = False) -> str:
    """Format RetrievedItem results as JSON or human-readable terminal text."""
    if as_json:
        return json.dumps(
            {"query": query, "results": [item.model_dump() for item in items]},
            ensure_ascii=False,
            indent=2,
        )

    if not items:
        return "No matching chunks found."

    lines = [f"Top {len(items)} results for: {query}", ""]
    for rank, item in enumerate(items, 1):
        pages = ", ".join(str(page) for page in item.page_numbers) or "unknown"
        title = item.metadata.get("title") or "Untitled"
        lines.append(f"#{rank}  score={item.score:.4f}")
        lines.append(f"{title} | {item.source or 'unknown source'} | pages: {pages}")
        lines.append(display_text(item.original_text, max_chars))
        lines.append("")
    return "\n".join(lines).rstrip()


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.query.strip():
        parser.error("query must not be empty")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if args.max_chars < 1:
        parser.error("max chars must be positive")
    if args.qdrant_timeout is not None and args.qdrant_timeout <= 0:
        parser.error("qdrant timeout must be positive")

    cfg = resolve_search_config(args)
    ret_cfg = cfg.get("retrieval", {}) if isinstance(cfg.get("retrieval"), dict) else {}
    retriever_path = ret_cfg.get("retriever_path")
    if retriever_path:
        retriever_cls = load_retriever_class_from_path(retriever_path)
    else:
        metric = ret_cfg.get("metric")
        registry_name = f"dense_{metric}" if metric in {"cosine", "dot", "euclidean"} else "dense"
        retriever_cls = get("retriever", registry_name)
    retriever = retriever_cls.from_config(cfg)

    filters: dict[str, Any] = {}
    if args.language:
        filters["language"] = args.language
    if args.document_id:
        filters["document_id"] = args.document_id

    limit = args.limit if args.limit is not None else int(cfg.get("retrieval", {}).get("top_k", 5))
    items = retriever.search(args.query, limit=limit, filters=filters or None)
    print(format_results(args.query, items, max_chars=args.max_chars, as_json=args.json))


if __name__ == "__main__":
    main()
