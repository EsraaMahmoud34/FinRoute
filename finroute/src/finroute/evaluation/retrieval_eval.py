"""Retrieval evaluation runner and metrics for BM25, Dense, and Hybrid search."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from finroute.core.config import BM25_INDEX_DIR, PROJECT_ROOT, RETRIEVAL_CONFIG, RUNS_DIR
from finroute.core.schemas import RetrievalRequest, RetrievalResponse, RetrievedItem
from finroute.retrieval.service import RetrievalEngine


def dedupe_page_ids(items: list[RetrievedItem]) -> list[str]:
    """Return unique page_ids in rank order of first appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        for pid in item.page_ids:
            if pid not in seen:
                seen.add(pid)
                ordered.append(pid)
    return ordered


def dedupe_sources(items: list[RetrievedItem]) -> list[str]:
    """Return unique normalized source paths in rank order of first appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        src = item.source.replace("\\", "/")
        if src and src not in seen:
            seen.add(src)
            ordered.append(src)
    return ordered


def hit_at_k(ranked_ids: list[str], gold_ids: set[str], k: int) -> float:
    """Return 1.0 if any gold_id appears in ranked_ids[:k], else 0.0."""
    if not gold_ids or k <= 0:
        return 0.0
    return 1.0 if any(rid in gold_ids for rid in ranked_ids[:k]) else 0.0


def recall_at_k(ranked_ids: list[str], gold_ids: set[str], k: int) -> float:
    """Return fraction of gold_ids found within ranked_ids[:k]."""
    if not gold_ids or k <= 0:
        return 0.0
    found = sum(1 for rid in ranked_ids[:k] if rid in gold_ids)
    return found / len(gold_ids)


def mrr_at_k(ranked_ids: list[str], gold_ids: set[str], k: int | None = None) -> float:
    """Return reciprocal rank (1/rank) of first relevant item within top-k (or all)."""
    if not gold_ids:
        return 0.0
    window = ranked_ids[:k] if k is not None else ranked_ids
    for rank, rid in enumerate(window, 1):
        if rid in gold_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: list[str], gold_ids: set[str], k: int) -> float:
    """Return binary nDCG@k over deduplicated ranked_ids."""
    if not gold_ids or k <= 0:
        return 0.0
    dcg = 0.0
    for idx, rid in enumerate(ranked_ids[:k], 1):
        if rid in gold_ids:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(gold_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (0..100) for latency reporting."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def score_response(
    response: RetrievalResponse,
    *,
    gold_page_ids: set[str],
    gold_sources: set[str],
) -> dict[str, Any]:
    """Compute per-query quality and latency metrics for one RetrievalResponse."""
    ranked_pages = dedupe_page_ids(response.items)
    ranked_sources = dedupe_sources(response.items)
    d = response.diagnostics
    return {
        "recall_at_1": recall_at_k(ranked_pages, gold_page_ids, 1),
        "recall_at_3": recall_at_k(ranked_pages, gold_page_ids, 3),
        "recall_at_5": recall_at_k(ranked_pages, gold_page_ids, 5),
        "recall_at_10": recall_at_k(ranked_pages, gold_page_ids, 10),
        "hit_at_1": hit_at_k(ranked_pages, gold_page_ids, 1),
        "hit_at_3": hit_at_k(ranked_pages, gold_page_ids, 3),
        "hit_at_5": hit_at_k(ranked_pages, gold_page_ids, 5),
        "hit_at_10": hit_at_k(ranked_pages, gold_page_ids, 10),
        "mrr": mrr_at_k(ranked_pages, gold_page_ids),
        "ndcg_at_5": ndcg_at_k(ranked_pages, gold_page_ids, 5),
        "ndcg_at_10": ndcg_at_k(ranked_pages, gold_page_ids, 10),
        "doc_hit_at_5": hit_at_k(ranked_sources, gold_sources, 5),
        "total_ms": d.total_ms,
        "bm25_ms": d.bm25_ms,
        "embed_ms": d.embed_ms,
        "dense_ms": d.dense_ms,
        "fusion_ms": d.fusion_ms,
        "bm25_score_margin": d.bm25_score_margin,
        "dense_score_margin": d.dense_score_margin,
        "sparse_dense_jaccard": d.sparse_dense_jaccard,
    }


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-query metric rows into mean quality and P50/P95 latency."""
    if not rows:
        return {"count": 0}
    n = len(rows)
    mean_keys = [
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "recall_at_10",
        "hit_at_1",
        "hit_at_3",
        "hit_at_5",
        "hit_at_10",
        "mrr",
        "ndcg_at_5",
        "ndcg_at_10",
        "doc_hit_at_5",
        "bm25_ms",
        "embed_ms",
        "dense_ms",
        "fusion_ms",
    ]
    summary: dict[str, Any] = {"count": n}
    for key in mean_keys:
        summary[key] = sum(float(r[key]) for r in rows) / n

    latencies = [float(r["total_ms"]) for r in rows]
    summary["mean_ms"] = sum(latencies) / n
    summary["p50_ms"] = percentile(latencies, 50.0)
    summary["p95_ms"] = percentile(latencies, 95.0)

    margins = [float(r["bm25_score_margin"]) for r in rows if r["bm25_score_margin"] is not None]
    summary["mean_bm25_margin"] = sum(margins) / len(margins) if margins else None
    jaccards = [float(r["sparse_dense_jaccard"]) for r in rows if r["sparse_dense_jaccard"] is not None]
    summary["mean_sparse_dense_jaccard"] = sum(jaccards) / len(jaccards) if jaccards else None
    return summary


def _snippet(text: str, max_chars: int = 160) -> str:
    flat = " ".join((text or "").split())
    if len(flat) <= max_chars:
        return flat
    return flat[:max_chars].rstrip() + "…"


def _format_summary_table(by_strategy: dict[str, dict[str, Any]]) -> str:
    header = (
        "| Strategy | N | R@1 | R@3 | R@5 | R@10 | MRR | nDCG@5 | nDCG@10 | DocHit@5 | Mean ms | P50 ms | P95 ms |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for strat, m in by_strategy.items():
        lines.append(
            f"| {strat} | {m['count']} | "
            f"{m['recall_at_1']:.3f} | {m['recall_at_3']:.3f} | {m['recall_at_5']:.3f} | {m['recall_at_10']:.3f} | "
            f"{m['mrr']:.3f} | {m['ndcg_at_5']:.3f} | {m['ndcg_at_10']:.3f} | {m['doc_hit_at_5']:.3f} | "
            f"{m['mean_ms']:.1f} | {m['p50_ms']:.1f} | {m['p95_ms']:.1f} |"
        )
    return "\n".join(lines)


def _format_category_table(by_cat: dict[str, dict[str, dict[str, Any]]]) -> str:
    header = "| Category | Strategy | N | R@5 | Hit@5 | MRR | nDCG@10 | DocHit@5 | Mean ms |"
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for cat, strat_map in by_cat.items():
        for strat, m in strat_map.items():
            lines.append(
                f"| {cat} | {strat} | {m['count']} | "
                f"{m['recall_at_5']:.3f} | {m['hit_at_5']:.3f} | {m['mrr']:.3f} | "
                f"{m['ndcg_at_10']:.3f} | {m['doc_hit_at_5']:.3f} | {m['mean_ms']:.1f} |"
            )
    return "\n".join(lines)


def _build_report_md(
    *,
    queries: list[dict[str, Any]],
    strategies: list[str],
    by_strategy: dict[str, dict[str, Any]],
    by_category: dict[str, dict[str, dict[str, Any]]],
    trace_map: dict[tuple[str, str], dict[str, Any]],
    bm25_size_mb: float,
    warmup_ms: float,
    show_outputs: int,
) -> str:
    parts = [
        "# FinRoute Retrieval Evaluation Report",
        "",
        f"- **Queries:** {len(queries)}",
        f"- **Strategies:** {', '.join(strategies)}",
        f"- **BM25 Index Size:** {bm25_size_mb:.2f} MB",
        f"- **Warm-up Time (excluded from P50/P95):** {warmup_ms:.1f} ms",
        "",
        "## Overall Metrics",
        "",
        _format_summary_table(by_strategy),
        "",
        "## Per-Category Breakdown",
        "",
        _format_category_table(by_category),
        "",
        f"## Top-{show_outputs} Retrieved Outputs Per Query",
        "",
    ]

    for q in queries:
        qid = q["id"]
        gold_pages = set(q.get("gold_page_ids", []))
        gold_sources = {s.replace("\\", "/") for s in q.get("gold_sources", [])}
        parts.append(f"### [{qid}] ({q.get('category', 'general')}) `{q['query']}`")
        parts.append(f"- Gold pages: `{sorted(gold_pages)}`")
        for strat in strategies:
            entry = trace_map[(qid, strat)]
            m = entry["metrics"]
            d = entry["response"]["diagnostics"]
            parts.append(
                f"- **{strat}** (`R@5={m['recall_at_5']:.2f}`, `MRR={m['mrr']:.2f}`, "
                f"`{d['total_ms']:.1f} ms`, `bm25_margin={d['bm25_score_margin']}`, "
                f"`jaccard={d['sparse_dense_jaccard']}`):"
            )
            for rank, item in enumerate(entry["response"]["items"][:show_outputs], 1):
                is_page_hit = bool(set(item["page_ids"]) & gold_pages)
                is_doc_hit = item["source"].replace("\\", "/") in gold_sources
                tag = "HIT(page)" if is_page_hit else ("HIT(doc)" if is_doc_hit else "MISS")
                parts.append(
                    f"  {rank}. [{tag}] score={item['score']:.4f} | "
                    f"`{item['source']}` pages={item['page_numbers']} | "
                    f"channels={item['channel_ranks']} -> {_snippet(item['original_text'])}"
                )
        parts.append("")
    return "\n".join(parts)


def main() -> None:
    default_queries = PROJECT_ROOT / "configs" / "eval" / "smoke_queries.json"
    default_bm25 = BM25_INDEX_DIR / str(RETRIEVAL_CONFIG.get("bm25_index_name", "finroute_chunks"))

    parser = argparse.ArgumentParser(description="Evaluate BM25, Dense, and Hybrid retrieval on FinRoute")
    parser.add_argument("--queries", type=Path, default=default_queries, help="JSON/JSONL benchmark queries file")
    parser.add_argument("--strategies", default="bm25,dense,hybrid", help="Comma-separated strategies")
    parser.add_argument("--limit", type=int, default=10, help="Top-k results to retrieve per query")
    parser.add_argument("--bm25-k", type=int, default=int(RETRIEVAL_CONFIG.get("bm25_top_k", 20)))
    parser.add_argument("--dense-k", type=int, default=int(RETRIEVAL_CONFIG.get("dense_top_k", 20)))
    parser.add_argument("--rrf-k", type=int, default=int(RETRIEVAL_CONFIG.get("rrf_k", 60)))
    parser.add_argument("--bm25-weight", type=float, default=float(RETRIEVAL_CONFIG.get("bm25_weight", 1.0)))
    parser.add_argument("--dense-weight", type=float, default=float(RETRIEVAL_CONFIG.get("dense_weight", 1.0)))
    parser.add_argument("--qdrant-url", default=str(RETRIEVAL_CONFIG.get("qdrant_url", "http://localhost:6333")))
    parser.add_argument("--qdrant-api-key", default=None)
    parser.add_argument("--collection", default=str(RETRIEVAL_CONFIG.get("collection", "finroute_chunks")))
    parser.add_argument("--bm25-index", type=Path, default=default_bm25)
    parser.add_argument("--model", default=str(RETRIEVAL_CONFIG.get("embedding_model", "BAAI/bge-m3")))
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--show-outputs", type=int, default=3, help="Top retrieved items per query to print")
    args = parser.parse_args()

    if not args.queries.is_file():
        parser.error(f"Queries file does not exist: {args.queries}")
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    for s in strategies:
        if s not in {"bm25", "dense", "hybrid"}:
            parser.error(f"Unsupported strategy {s!r}")

    raw_text = args.queries.read_text(encoding="utf-8-sig")
    if args.queries.suffix.lower() == ".jsonl":
        queries = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        queries = json.loads(raw_text)
    if not queries:
        parser.error("No queries found in benchmark file")

    engine = RetrievalEngine(
        bm25_index_dir=args.bm25_index,
        qdrant_url=args.qdrant_url,
        collection=args.collection,
        qdrant_api_key=args.qdrant_api_key,
        model_name=args.model,
        device=args.device,
    )

    # Warm up selected backends so model/index load isn't counted in query P50/P95 latency.
    t_warm = time.perf_counter()
    warmup_strategy = "hybrid" if ("hybrid" in strategies or ("bm25" in strategies and "dense" in strategies)) else strategies[0]
    engine.retrieve(
        RetrievalRequest(
            query=queries[0]["query"],
            strategy=warmup_strategy,  # type: ignore[arg-type]
            limit=args.limit,
            bm25_top_k=args.bm25_k,
            dense_top_k=args.dense_k,
            rrf_k=args.rrf_k,
            bm25_weight=args.bm25_weight,
            dense_weight=args.dense_weight,
        )
    )
    warmup_ms = (time.perf_counter() - t_warm) * 1000.0

    bm25_size_mb = (
        engine.bm25_retriever.store.disk_size_bytes() / (1024 * 1024)
        if any(s in {"bm25", "hybrid"} for s in strategies)
        else 0.0
    )

    per_strat_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_cat_strat_rows: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    trace_map: dict[tuple[str, str], dict[str, Any]] = {}
    per_query_records: list[dict[str, Any]] = []

    for q in queries:
        qid = str(q["id"])
        cat = str(q.get("category", "general"))
        gold_pages = set(q.get("gold_page_ids", []))
        gold_sources = {s.replace("\\", "/") for s in q.get("gold_sources", [])}
        for strat in strategies:
            req = RetrievalRequest(
                query=q["query"],
                strategy=strat,  # type: ignore[arg-type]
                limit=args.limit,
                bm25_top_k=args.bm25_k,
                dense_top_k=args.dense_k,
                rrf_k=args.rrf_k,
                bm25_weight=args.bm25_weight,
                dense_weight=args.dense_weight,
            )
            resp = engine.retrieve(req)
            scored = score_response(resp, gold_page_ids=gold_pages, gold_sources=gold_sources)
            per_strat_rows[strat].append(scored)
            per_cat_strat_rows[cat][strat].append(scored)

            record = {
                "query_id": qid,
                "category": cat,
                "query": q["query"],
                "gold_page_ids": sorted(gold_pages),
                "gold_sources": sorted(gold_sources),
                "strategy": strat,
                "metrics": scored,
                "response": resp.model_dump(),
            }
            trace_map[(qid, strat)] = record
            per_query_records.append(record)

    by_strategy = {s: aggregate_metrics(per_strat_rows[s]) for s in strategies}
    by_category = {
        cat: {s: aggregate_metrics(strat_map[s]) for s in strategies if strat_map.get(s)}
        for cat, strat_map in per_cat_strat_rows.items()
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.runs_dir / f"{timestamp}__retrieval_eval"
    run_dir.mkdir(parents=True, exist_ok=True)

    metrics_payload = {
        "timestamp_utc": timestamp,
        "queries_file": str(args.queries),
        "num_queries": len(queries),
        "strategies": strategies,
        "config": {
            "limit": args.limit,
            "bm25_top_k": args.bm25_k,
            "dense_top_k": args.dense_k,
            "rrf_k": args.rrf_k,
            "bm25_weight": args.bm25_weight,
            "dense_weight": args.dense_weight,
            "bm25_index_size_mb": round(bm25_size_mb, 4),
            "warmup_ms": round(warmup_ms, 2),
        },
        "overall": by_strategy,
        "by_category": by_category,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (run_dir / "per_query.jsonl").open("w", encoding="utf-8") as stream:
        for row in per_query_records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    report_md = _build_report_md(
        queries=queries,
        strategies=strategies,
        by_strategy=by_strategy,
        by_category=by_category,
        trace_map=trace_map,
        bm25_size_mb=bm25_size_mb,
        warmup_ms=warmup_ms,
        show_outputs=args.show_outputs,
    )
    (run_dir / "report.md").write_text(report_md, encoding="utf-8")

    print("=" * 96)
    print(f"FinRoute Retrieval Evaluation ({len(queries)} queries | BM25 disk={bm25_size_mb:.2f} MB | warmup={warmup_ms:.1f} ms)")
    print("=" * 96)
    print(_format_summary_table(by_strategy))
    print("\n--- Per-Category Breakdown ---")
    print(_format_category_table(by_category))
    print(f"\n--- Sample Top-{args.show_outputs} Retrieved Outputs ---")
    for q in queries:
        qid = q["id"]
        gold_pages = set(q.get("gold_page_ids", []))
        gold_sources = {s.replace("\\", "/") for s in q.get("gold_sources", [])}
        print(f"\n[{qid}] ({q.get('category', 'general')}) {q['query']}")
        for strat in strategies:
            entry = trace_map[(qid, strat)]
            m = entry["metrics"]
            d = entry["response"]["diagnostics"]
            print(
                f"  [{strat}] R@5={m['recall_at_5']:.2f} MRR={m['mrr']:.2f} "
                f"total={d['total_ms']:.1f}ms"
            )
            for rank, item in enumerate(entry["response"]["items"][:args.show_outputs], 1):
                is_page_hit = bool(set(item["page_ids"]) & gold_pages)
                is_doc_hit = item["source"].replace("\\", "/") in gold_sources
                tag = "HIT(page)" if is_page_hit else ("HIT(doc)" if is_doc_hit else "MISS")
                print(
                    f"    #{rank} [{tag}] score={item['score']:.4f} | "
                    f"{item['source']} pages={item['page_numbers']} | "
                    f"{_snippet(item['original_text'], 120)}"
                )
    print(f"\nSaved evaluation artifacts to: {run_dir}")


if __name__ == "__main__":
    main()
