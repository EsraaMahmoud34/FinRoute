"""Reciprocal Rank Fusion (RRF) and router signal helpers."""

from __future__ import annotations

from dataclasses import dataclass, field

from finroute.core.schemas import RetrievedItem


@dataclass
class _FusedCandidate:
    item: RetrievedItem
    rrf_score: float = 0.0
    channel_scores: dict[str, float] = field(default_factory=dict)
    channel_ranks: dict[str, int] = field(default_factory=dict)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[RetrievedItem]],
    *,
    k: int = 60,
    weights: dict[str, float] | None = None,
    limit: int | None = None,
) -> list[RetrievedItem]:
    """Merge ranked lists by chunk_id using weighted Reciprocal Rank Fusion."""
    if k < 1:
        raise ValueError("rrf_k must be >= 1")
    if limit is not None and limit < 1:
        raise ValueError("limit must be >= 1")

    channel_weights = weights or {}
    merged: dict[str, _FusedCandidate] = {}

    for channel, items in ranked_lists.items():
        weight = float(channel_weights.get(channel, 1.0))
        if weight < 0.0:
            raise ValueError(f"Weight for channel {channel!r} must be non-negative")
        seen_in_channel: set[str] = set()
        rank = 0
        for item in items:
            if item.chunk_id in seen_in_channel:
                continue
            seen_in_channel.add(item.chunk_id)
            rank += 1
            contribution = weight / (k + rank)

            if item.chunk_id not in merged:
                merged[item.chunk_id] = _FusedCandidate(item=item)
            entry = merged[item.chunk_id]
            entry.rrf_score += contribution
            entry.channel_scores[channel] = float(item.score)
            entry.channel_ranks[channel] = rank

    ordered = sorted(
        merged.values(),
        key=lambda entry: (
            -entry.rrf_score,
            min(entry.channel_ranks.values()),
            entry.item.chunk_id,
        ),
    )
    if limit is not None:
        ordered = ordered[:limit]

    results: list[RetrievedItem] = []
    for entry in ordered:
        scores = dict(entry.channel_scores)
        scores["rrf"] = float(entry.rrf_score)
        results.append(
            entry.item.model_copy(
                update={
                    "score": float(entry.rrf_score),
                    "retrieval_method": "hybrid_rrf",
                    "channel_scores": scores,
                    "channel_ranks": dict(entry.channel_ranks),
                }
            )
        )
    return results


def compute_score_margin(items: list[RetrievedItem]) -> tuple[float | None, float | None]:
    """Return (top1_score, top1 - top2) for router confidence/escalation signals."""
    if not items:
        return None, None
    top1 = float(items[0].score)
    if len(items) == 1:
        return top1, top1
    top2 = float(items[1].score)
    return top1, top1 - top2


def compute_overlap(
    bm25_items: list[RetrievedItem],
    dense_items: list[RetrievedItem],
) -> tuple[int, float]:
    """Return (intersection_count, jaccard_similarity) between two candidate sets."""
    bm25_ids = {item.chunk_id for item in bm25_items}
    dense_ids = {item.chunk_id for item in dense_items}
    union = bm25_ids | dense_ids
    if not union:
        return 0, 0.0
    intersection = len(bm25_ids & dense_ids)
    return intersection, intersection / len(union)
