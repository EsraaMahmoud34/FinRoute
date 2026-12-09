"""Compare multiple dense retrievers (by file path), compute evaluation metrics, and export Excel."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from finroute.core.config import PROJECT_ROOT, config_hash, load_config
from finroute.core.schemas import RetrievedItem
from finroute.evaluation.metrics import aggregate_metrics, evaluate_query_results
from finroute.evaluation.profiler import profile_query, summarize_profiles
from finroute.evaluation.tracker import RunTracker, current_git_sha
from finroute.retrieval.loader import load_retriever_from_path

DEFAULT_RETRIEVER_PATHS = [
    "src/finroute/retrieval/cosine/dense.py",
    "src/finroute/retrieval/dot/dense.py",
    "src/finroute/retrieval/euclidean/dense.py",
]

HEADER_FILL = PatternFill("solid", fgColor="17365D")
HEADER_FONT = Font(color="FFFFFF", bold=True)
ILLEGAL_EXCEL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _clean_excel(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, ensure_ascii=False)
    if isinstance(value, str):
        text = ILLEGAL_EXCEL_RE.sub("", value)
        return text[:31985] + " ...[truncated]" if len(text) > 32000 else text
    return value


def _write_sheet(ws, headers: list[str], rows: list[dict[str, Any]]) -> None:
    ws.append(headers)
    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(vertical="center", wrap_text=True)

    for row in rows:
        ws.append([_clean_excel(row.get(h)) for h in headers])

    ws.freeze_panes = "A2"
    if headers:
        ws.auto_filter.ref = ws.dimensions

    for idx, header in enumerate(headers, start=1):
        col_vals = [
            str(ws.cell(row=r, column=idx).value or "")
            for r in range(1, min(ws.max_row, 200) + 1)
        ]
        width = min(max(max((len(v) for v in col_vals), default=len(header)) + 2, 12), 52)
        if header in {"query", "text_snippet"}:
            width = 56
        ws.column_dimensions[get_column_letter(idx)].width = width
        if any(tag in header for tag in ("recall@", "ndcg@", "completeness@", "mrr", "jaccard")):
            for r in range(2, ws.max_row + 1):
                cell = ws.cell(row=r, column=idx)
                if isinstance(cell.value, (int, float)):
                    cell.number_format = "0.0000"
        elif any(tag in header for tag in ("score", "distance", "latency_ms", "gpu_sec", "rss_mb")):
            for r in range(2, ws.max_row + 1):
                cell = ws.cell(row=r, column=idx)
                if isinstance(cell.value, (int, float)):
                    cell.number_format = "0.0000" if "score" in header or "distance" in header else "0.00"

    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)


def load_benchmark_queries(path: str | Path) -> list[dict[str, Any]]:
    """Load evaluation queries from a JSON or JSONL benchmark file."""
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    if not resolved.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {resolved}")

    raw_text = resolved.read_text(encoding="utf-8-sig").strip()
    if not raw_text:
        raise ValueError(f"Benchmark file is empty: {resolved}")

    if resolved.suffix.lower() == ".json":
        data = json.loads(raw_text)
        records = data.get("queries", data) if isinstance(data, dict) else data
    else:
        records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    if not isinstance(records, list) or not records:
        raise ValueError(f"No queries found in benchmark file: {resolved}")

    normalized: list[dict[str, Any]] = []
    for idx, rec in enumerate(records, start=1):
        if isinstance(rec, str):
            rec = {"query": rec}
        query_text = str(rec.get("query", "")).strip()
        if not query_text:
            raise ValueError(f"Benchmark row {idx} has an empty query")
        normalized.append(
            {
                "query_id": str(rec.get("query_id") or f"q_{idx:03d}"),
                "query": query_text,
                "relevant_page_ids": list(rec.get("relevant_page_ids") or []),
                "relevant_chunk_ids": list(rec.get("relevant_chunk_ids") or []),
                "relevant_document_ids": list(rec.get("relevant_document_ids") or []),
            }
        )
    return normalized


def _resolve_relevance(record: dict[str, Any], preferred_id_field: str | None = None) -> tuple[str, list[str]]:
    if preferred_id_field == "chunk_id" and record.get("relevant_chunk_ids"):
        return "chunk_id", list(record["relevant_chunk_ids"])
    if preferred_id_field == "document_id" and record.get("relevant_document_ids"):
        return "document_id", list(record["relevant_document_ids"])
    if record.get("relevant_page_ids"):
        return "page_ids", list(record["relevant_page_ids"])
    if record.get("relevant_chunk_ids"):
        return "chunk_id", list(record["relevant_chunk_ids"])
    if record.get("relevant_document_ids"):
        return "document_id", list(record["relevant_document_ids"])
    return preferred_id_field or "page_ids", []


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def evaluate_retrievers(
    retrievers: dict[str, Any],
    queries: Sequence[dict[str, Any]],
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
    top_k: int = 10,
    id_field: str | None = None,
    retriever_paths: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run all retrievers across ``queries``, compute metrics, and build comparison tables."""
    if not retrievers:
        raise ValueError("At least one retriever is required")
    if not queries:
        raise ValueError("At least one query is required")
    effective_k = max(top_k, max(ks))
    paths_map = retriever_paths or {}

    method_names = list(retrievers.keys())
    baseline_name = method_names[0]

    per_method_summary: list[dict[str, Any]] = []
    per_query_traces: list[dict[str, Any]] = []
    detailed_rank_rows: list[dict[str, Any]] = []
    by_method_query: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in method_names}
    by_method_items: dict[str, dict[str, list[RetrievedItem]]] = {name: {} for name in method_names}

    for name, retriever in retrievers.items():
        profiles = []
        query_metric_rows: list[dict[str, Any]] = []
        for qrec in queries:
            qid = qrec["query_id"]
            qtext = qrec["query"]
            field_used, rel_ids = _resolve_relevance(qrec, preferred_id_field=id_field)

            with profile_query() as prof:
                items = retriever.search(qtext, limit=effective_k)
            profiles.append(prof)
            by_method_items[name][qid] = items

            eval_row = evaluate_query_results(items, rel_ids, ks=ks, id_field=field_used)
            eval_row["query_id"] = qid
            eval_row["query"] = qtext
            eval_row["latency_ms"] = prof.latency_ms
            query_metric_rows.append(eval_row)
            by_method_query[name][qid] = eval_row

            rel_set = set(rel_ids)
            for rank, item in enumerate(items, start=1):
                if field_used == "page_ids":
                    item_ids = set(item.page_ids) if item.page_ids else {item.chunk_id}
                elif field_used == "chunk_id":
                    item_ids = {item.chunk_id}
                else:
                    item_ids = {item.document_id}
                detailed_rank_rows.append(
                    {
                        "method": name,
                        "metric": getattr(retriever, "metric", name),
                        "query_id": qid,
                        "query": qtext,
                        "rank": rank,
                        "score": item.score,
                        "raw_distance": item.metadata.get("raw_distance"),
                        "chunk_id": item.chunk_id,
                        "document_id": item.document_id,
                        "source": item.source,
                        "page_numbers": ", ".join(str(p) for p in item.page_numbers),
                        "page_ids": ", ".join(item.page_ids),
                        "is_relevant": bool(rel_set & item_ids) if rel_set else None,
                        "text_snippet": item.original_text[:300].replace("\n", " "),
                    }
                )

            per_query_traces.append(
                {
                    "method": name,
                    "retriever_path": paths_map.get(name, ""),
                    "query_id": qid,
                    "query": qtext,
                    "retrieved_chunk_ids": [it.chunk_id for it in items],
                    "retrieved_page_ids": eval_row["retrieved_ids"],
                    "scores": [it.score for it in items],
                    "latency_ms": prof.latency_ms,
                    **{k: v for k, v in eval_row.items() if k not in {"query_id", "query", "retrieved_ids"}},
                }
            )

        agg = aggregate_metrics(query_metric_rows)
        prof_summary = summarize_profiles(profiles)
        summary_row = {
            "method": name,
            "metric": getattr(retriever, "metric", name),
            "retriever_path": paths_map.get(name, ""),
            "num_queries": agg.get("num_queries", len(queries)),
            "mrr": agg.get("mrr"),
        }
        for k in ks:
            summary_row[f"recall@{k}"] = agg.get(f"recall@{k}")
            summary_row[f"ndcg@{k}"] = agg.get(f"ndcg@{k}")
            summary_row[f"completeness@{k}"] = agg.get(f"completeness@{k}")
        summary_row.update(
            {
                "mean_top1_score": agg.get("top1_score"),
                "mean_score": agg.get("mean_score"),
                "mean_min_score": agg.get("min_score"),
                "mean_max_score": agg.get("max_score"),
                "mean_score_spread": agg.get("score_spread"),
                "mean_latency_ms": prof_summary["mean_latency_ms"],
                "p50_latency_ms": prof_summary["p50_latency_ms"],
                "p95_latency_ms": prof_summary["p95_latency_ms"],
                "total_gpu_sec": prof_summary["total_gpu_sec"],
                "peak_rss_mb": prof_summary["peak_rss_mb"],
            }
        )
        per_method_summary.append(summary_row)

    # Build side-by-side per-query score comparison across methods
    score_comparison_rows: list[dict[str, Any]] = []
    for qrec in queries:
        qid = qrec["query_id"]
        row: dict[str, Any] = {"query_id": qid, "query": qrec["query"]}
        base_items = by_method_items[baseline_name][qid]
        base_chunks = [it.chunk_id for it in base_items]
        base_top1_score = base_items[0].score if base_items else None
        base_mean_score = by_method_query[baseline_name][qid].get("mean_score")

        for name in method_names:
            items = by_method_items[name][qid]
            qmetrics = by_method_query[name][qid]
            chunks = [it.chunk_id for it in items]
            top1_score = items[0].score if items else None
            row[f"{name}_top1_score"] = top1_score
            row[f"{name}_mean_score"] = qmetrics.get("mean_score")
            row[f"{name}_top1_chunk"] = chunks[0] if chunks else ""
            row[f"{name}_mrr"] = qmetrics.get("mrr")
            row[f"{name}_recall@5"] = qmetrics.get("recall@5")
            row[f"{name}_ndcg@5"] = qmetrics.get("ndcg@5")
            row[f"{name}_latency_ms"] = qmetrics.get("latency_ms")
            if name != baseline_name:
                row[f"{name}_vs_{baseline_name}_top1_diff"] = (
                    (top1_score - base_top1_score)
                    if (top1_score is not None and base_top1_score is not None)
                    else None
                )
                row[f"{name}_vs_{baseline_name}_mean_diff"] = (
                    (qmetrics.get("mean_score") - base_mean_score)
                    if (qmetrics.get("mean_score") is not None and base_mean_score is not None)
                    else None
                )
                row[f"{name}_vs_{baseline_name}_jaccard@{effective_k}"] = _jaccard(chunks, base_chunks)
                row[f"{name}_vs_{baseline_name}_same_top1"] = (
                    (chunks[0] == base_chunks[0]) if (chunks and base_chunks) else None
                )
        score_comparison_rows.append(row)

    return {
        "summary": per_method_summary,
        "score_comparison": score_comparison_rows,
        "per_query_results": detailed_rank_rows,
        "per_query_traces": per_query_traces,
    }


def export_comparison_excel(
    results: dict[str, Any],
    output_path: str | Path,
    *,
    metadata_rows: list[dict[str, Any]] | None = None,
) -> Path:
    """Export dense retrieval evaluation & score comparison tables to Excel (.xlsx)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    ws_summary = wb.active
    ws_summary.title = "Summary"
    summary_rows = results.get("summary", [])
    if summary_rows:
        _write_sheet(ws_summary, list(summary_rows[0].keys()), summary_rows)

    ws_compare = wb.create_sheet("Score Comparison")
    compare_rows = results.get("score_comparison", [])
    if compare_rows:
        _write_sheet(ws_compare, list(compare_rows[0].keys()), compare_rows)

    ws_detail = wb.create_sheet("Per-Query Results")
    detail_rows = results.get("per_query_results", [])
    if detail_rows:
        _write_sheet(ws_detail, list(detail_rows[0].keys()), detail_rows)

    if metadata_rows:
        ws_meta = wb.create_sheet("Run Metadata")
        _write_sheet(ws_meta, ["key", "value"], metadata_rows)

    wb.save(out)
    return out


def _method_label_from_path(path_str: str) -> str:
    p = Path(path_str)
    if p.stem == "dense" and p.parent.name not in {"", "retrieval"}:
        return p.parent.name
    return p.stem


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate & compare dense retrieval methods (cosine, dot, euclidean) and export Excel"
    )
    parser.add_argument(
        "--retriever-paths",
        nargs="+",
        default=DEFAULT_RETRIEVER_PATHS,
        help="Retriever Python file paths to compare",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML preset path")
    parser.add_argument("--benchmark", type=Path, default=None, help="JSON/JSONL file of evaluation queries")
    parser.add_argument("--queries", nargs="+", default=None, help="Inline query strings if no benchmark file")
    parser.add_argument("--id-field", choices=("page_ids", "chunk_id", "document_id"), default=None)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10])
    parser.add_argument("--qdrant-url", default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--scoring-mode", choices=("auto", "store", "exact"), default="auto")
    parser.add_argument("--experiment-name", default="dense_metric_comparison")
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--xlsx", type=Path, default=None, help="Optional extra path for summary .xlsx export")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.top_k < 1 or any(k < 1 for k in args.ks):
        parser.error("top-k and ks must be positive")

    overrides: dict[str, Any] = {"retrieval": {"top_k": args.top_k, "scoring_mode": args.scoring_mode}}
    if args.model:
        overrides["embedder"] = {"model_name": args.model}
    if args.device:
        overrides.setdefault("embedder", {})["device"] = args.device
    if args.qdrant_url:
        overrides.setdefault("qdrant", {})["url"] = args.qdrant_url
    if args.collection:
        overrides.setdefault("qdrant", {})["collection"] = args.collection

    cfg = load_config(args.config, overrides=overrides)

    if args.benchmark is not None:
        queries = load_benchmark_queries(args.benchmark)
    elif args.queries:
        queries = [
            {
                "query_id": f"q_{i:03d}",
                "query": q,
                "relevant_page_ids": [],
                "relevant_chunk_ids": [],
                "relevant_document_ids": [],
            }
            for i, q in enumerate(args.queries, start=1)
        ]
    else:
        default_bench = PROJECT_ROOT / "data" / "benchmarks" / "sample_dense_eval.jsonl"
        if default_bench.is_file():
            queries = load_benchmark_queries(default_bench)
        else:
            parser.error("Provide --benchmark <file> or --queries <text...>")

    # Share one Embedder and QdrantChunkStore instance across the compared retrievers
    from finroute.embeddings.embeddings import Embedder
    from finroute.stores.vector_store import QdrantChunkStore

    emb_cfg = cfg.get("embedder", {})
    qdrant_cfg = cfg.get("qdrant", {})
    shared_embedder = Embedder(
        model_name=str(emb_cfg.get("model_name", "BAAI/bge-m3")),
        device=emb_cfg.get("device"),
        batch_size=int(emb_cfg.get("batch_size", 16)),
        return_sparse=False,
        return_colbert=False,
    )
    shared_store = QdrantChunkStore(
        url=str(qdrant_cfg.get("url", "http://localhost:6333")),
        collection=str(qdrant_cfg.get("collection", "finroute_chunks")),
        api_key=qdrant_cfg.get("api_key"),
        timeout_seconds=float(qdrant_cfg.get("timeout_seconds", 120.0)),
    )

    retrievers: dict[str, Any] = {}
    path_map: dict[str, str] = {}
    for p_str in args.retriever_paths:
        label = _method_label_from_path(p_str)
        if label in retrievers:
            label = f"{label}_{len(retrievers) + 1}"
        retrievers[label] = load_retriever_from_path(
            p_str,
            cfg=cfg,
            embedder=shared_embedder,
            store=shared_store,
        )
        path_map[label] = str(p_str)

    results = evaluate_retrievers(
        retrievers,
        queries,
        ks=args.ks,
        top_k=args.top_k,
        id_field=args.id_field,
        retriever_paths=path_map,
    )

    tracker = RunTracker(args.experiment_name, runs_dir=args.runs_dir)
    resolved_cfg = {**cfg, "retriever_paths": path_map, "benchmark": str(args.benchmark or "inline")}
    tracker.save_config(resolved_cfg)
    tracker.save_metrics({"methods": results["summary"]})
    tracker.save_per_query(results["per_query_traces"])

    meta_rows = [
        {"key": "git_commit_sha", "value": current_git_sha()},
        {"key": "config_hash", "value": config_hash(resolved_cfg)},
        {"key": "model_name", "value": emb_cfg.get("model_name", "BAAI/bge-m3")},
        {"key": "qdrant_url", "value": qdrant_cfg.get("url", "http://localhost:6333")},
        {"key": "collection", "value": qdrant_cfg.get("collection", "finroute_chunks")},
        {"key": "scoring_mode", "value": args.scoring_mode},
        {"key": "num_queries", "value": len(queries)},
        {"key": "run_dir", "value": str(tracker.run_dir)},
    ]
    run_xlsx = export_comparison_excel(results, tracker.run_dir / "summary.xlsx", metadata_rows=meta_rows)
    if args.xlsx is not None:
        extra_out = Path(args.xlsx)
        if not extra_out.is_absolute():
            extra_out = PROJECT_ROOT / extra_out
        export_comparison_excel(results, extra_out, metadata_rows=meta_rows)

    print(f"Saved run artifacts to: {tracker.run_dir}")
    print(f"Saved Excel comparison to: {run_xlsx}")
    for row in results["summary"]:
        print(
            f"  [{row['method']}] MRR={row.get('mrr')} | Recall@5={row.get('recall@5')} | "
            f"nDCG@5={row.get('ndcg@5')} | Comp@5={row.get('completeness@5')} | "
            f"Top1Score={row.get('mean_top1_score')} | MeanScore={row.get('mean_score')} | "
            f"P50={row.get('p50_latency_ms'):.2f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
