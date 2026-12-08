"""Retrieval evaluation metrics: Recall@k, MRR, nDCG@k, Completeness@k, and score summaries."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

from finroute.core.schemas import RetrievedItem


def deduplicate_ordered(ids: Iterable[str]) -> list[str]:
    """Preserve first-seen rank order while deduplicating retrieved IDs."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item_id in ids:
        if not item_id or item_id in seen:
            continue
        seen.add(item_id)
        ordered.append(item_id)
    return ordered


def extract_item_ids(
    items: Sequence[RetrievedItem],
    *,
    id_field: str = "page_ids",
) -> list[str]:
    """Extract ordered, deduplicated evidence IDs from RetrievedItem results."""
    raw_ids: list[str] = []
    for item in items:
        if id_field == "page_ids":
            if item.page_ids:
                raw_ids.extend(item.page_ids)
            elif item.chunk_id:
                raw_ids.append(item.chunk_id)
        elif id_field == "chunk_id":
            if item.chunk_id:
                raw_ids.append(item.chunk_id)
        elif id_field == "document_id":
            if item.document_id:
                raw_ids.append(item.document_id)
        else:
            raise ValueError(f"Unsupported id_field {id_field!r}. Use 'page_ids', 'chunk_id', or 'document_id'")
    return deduplicate_ordered(raw_ids)


def _relevant_weights(
    relevant: Sequence[str] | set[str] | dict[str, float],
) -> dict[str, float]:
    if isinstance(relevant, dict):
        return {str(k): float(v) for k, v in relevant.items() if float(v) > 0}
    return {str(k): 1.0 for k in relevant if str(k)}


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str] | set[str] | dict[str, float],
    k: int,
) -> float:
    """Fraction of relevant IDs present in the top-k deduplicated retrieved IDs."""
    if k < 1:
        raise ValueError("k must be positive")
    rel = _relevant_weights(relevant_ids)
    if not rel:
        return 0.0
    top_k = set(deduplicate_ordered(retrieved_ids)[:k])
    hits = sum(1 for rid in rel if rid in top_k)
    return hits / len(rel)


def completeness_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str] | set[str] | dict[str, float],
    k: int,
) -> float:
    """Binary multi-evidence completeness: 1.0 if ALL relevant IDs appear in top-k, else 0.0."""
    if k < 1:
        raise ValueError("k must be positive")
    rel = _relevant_weights(relevant_ids)
    if not rel:
        return 0.0
    top_k = set(deduplicate_ordered(retrieved_ids)[:k])
    return 1.0 if all(rid in top_k for rid in rel) else 0.0


def mrr(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str] | set[str] | dict[str, float],
    *,
    k: int | None = None,
) -> float:
    """Mean Reciprocal Rank for a single query (1 / rank of first relevant item)."""
    rel = _relevant_weights(relevant_ids)
    if not rel:
        return 0.0
    ordered = deduplicate_ordered(retrieved_ids)
    if k is not None:
        if k < 1:
            raise ValueError("k must be positive")
        ordered = ordered[:k]
    for rank, item_id in enumerate(ordered, start=1):
        if item_id in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str] | set[str] | dict[str, float],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain @ k (supports binary or graded relevance)."""
    if k < 1:
        raise ValueError("k must be positive")
    rel = _relevant_weights(relevant_ids)
    if not rel:
        return 0.0

    ordered = deduplicate_ordered(retrieved_ids)[:k]
    dcg = 0.0
    for rank, item_id in enumerate(ordered, start=1):
        gain = rel.get(item_id, 0.0)
        if gain > 0.0:
            dcg += gain / math.log2(rank + 1)

    ideal_gains = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal_gains, start=1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def score_stats(items: Sequence[RetrievedItem]) -> dict[str, float | None]:
    """Compute similarity score summary statistics for a ranked result list."""
    if not items:
        return {
            "top1_score": None,
            "mean_score": None,
            "min_score": None,
            "max_score": None,
            "score_spread": None,
        }
    scores = [float(item.score) for item in items]
    max_s = max(scores)
    min_s = min(scores)
    return {
        "top1_score": scores[0],
        "mean_score": sum(scores) / len(scores),
        "min_score": min_s,
        "max_score": max_s,
        "score_spread": max_s - min_s,
    }


def evaluate_query_results(
    items: Sequence[RetrievedItem],
    relevant_ids: Sequence[str] | set[str] | dict[str, float],
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
    id_field: str = "page_ids",
) -> dict[str, Any]:
    """Evaluate a single query's retrieved items against ground-truth evidence IDs."""
    ordered_ids = extract_item_ids(items, id_field=id_field)
    rel = _relevant_weights(relevant_ids)
    metrics: dict[str, Any] = {
        "has_ground_truth": bool(rel),
        "num_relevant": len(rel),
        "num_retrieved": len(items),
        "retrieved_ids": ordered_ids,
        "mrr": mrr(ordered_ids, rel) if rel else None,
    }
    for k in ks:
        metrics[f"recall@{k}"] = recall_at_k(ordered_ids, rel, k) if rel else None
        metrics[f"ndcg@{k}"] = ndcg_at_k(ordered_ids, rel, k) if rel else None
        metrics[f"completeness@{k}"] = completeness_at_k(ordered_ids, rel, k) if rel else None
    metrics.update(score_stats(items))
    return metrics


def aggregate_metrics(per_query_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Average numeric evaluation metrics across evaluated queries."""
    if not per_query_rows:
        return {}

    numeric_keys = [
        key
        for key in per_query_rows[0]
        if key not in {"query_id", "query", "retrieved_ids", "has_ground_truth", "num_relevant", "num_retrieved"}
    ]
    summary: dict[str, Any] = {"num_queries": len(per_query_rows)}
    for key in numeric_keys:
        vals = [
            float(row[key])
            for row in per_query_rows
            if isinstance(row.get(key), (int, float)) and not isinstance(row.get(key), bool)
        ]
        summary[key] = (sum(vals) / len(vals)) if vals else None
    return summary
