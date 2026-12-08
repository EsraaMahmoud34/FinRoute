"""Hybrid BM25 + Dense RRF retriever registered under ('retriever', 'hybrid')."""

from __future__ import annotations

import time
from typing import Any

from finroute.core.registry import register
from finroute.core.schemas import RetrievalFilters, RetrievedItem, matches_filters
from finroute.retrieval.bm25_retriever import BM25Retriever
from finroute.retrieval.dense import DenseRetriever
from finroute.retrieval.fusion import (
    compute_overlap,
    compute_score_margin,
    reciprocal_rank_fusion,
)


def _to_dense_dict_filters(filters: RetrievalFilters | None) -> dict[str, Any] | None:
    """Translate RetrievalFilters into Qdrant-compatible dict filters for DenseRetriever."""
    if filters is None:
        return None
    out: dict[str, Any] = {}
    if filters.languages:
        out["language"] = filters.languages[0] if len(filters.languages) == 1 else list(filters.languages)
    if filters.document_ids:
        out["document_id"] = filters.document_ids[0] if len(filters.document_ids) == 1 else list(filters.document_ids)
    return out or None


def _item_matches_filters(item: RetrievedItem, filters: RetrievalFilters | None) -> bool:
    if filters is None:
        return True
    payload = {
        "language": item.metadata.get("language"),
        "document_id": item.document_id,
        "source": item.source,
        "metadata": item.metadata,
    }
    return matches_filters(payload, filters)


def _infer_device(dense_retriever: Any) -> str:
    embedder = getattr(dense_retriever, "embedder", None)
    model = getattr(embedder, "model", None)
    target = getattr(model, "device", None)
    if target is not None:
        return str(target)
    return "cpu"


def run_dense_channel(
    dense_retriever: Any,
    query: str,
    *,
    limit: int,
    filters: RetrievalFilters | None = None,
) -> tuple[list[RetrievedItem], float, str]:
    """Execute teammate's DenseRetriever and normalize output items and timing."""
    dict_filters = _to_dense_dict_filters(filters)
    needs_post_filter = filters is not None and (filters.categories is not None or filters.sources is not None)
    fetch_limit = max(limit * 4, 40) if needs_post_filter else limit

    t0 = time.perf_counter()
    raw_items = dense_retriever.search(query, limit=fetch_limit, filters=dict_filters)
    dense_ms = (time.perf_counter() - t0) * 1000.0

    items: list[RetrievedItem] = []
    rank = 0
    for item in raw_items:
        if needs_post_filter and not _item_matches_filters(item, filters):
            continue
        rank += 1
        title = item.title or (item.metadata.get("title") if isinstance(item.metadata, dict) else None)
        if title is None and isinstance(item.metadata.get("document"), dict):
            title = item.metadata["document"].get("title")
        items.append(
            item.model_copy(
                update={
                    "title": str(title) if title is not None else None,
                    "retrieval_method": "dense",
                    "channel_scores": {"dense": float(item.score)},
                    "channel_ranks": {"dense": rank},
                }
            )
        )
        if len(items) >= limit:
            break

    return items, dense_ms, _infer_device(dense_retriever)


@register("retriever", "hybrid")
class HybridRetriever:
    """Combines BM25Retriever and teammate's DenseRetriever via Reciprocal Rank Fusion."""

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever | Any,
        *,
        bm25_top_k: int = 20,
        dense_top_k: int = 20,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> None:
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.bm25_top_k = bm25_top_k
        self.dense_top_k = dense_top_k
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

    def search_with_diagnostics(
        self,
        query: str,
        *,
        limit: int = 5,
        bm25_top_k: int | None = None,
        dense_top_k: int | None = None,
        rrf_k: int | None = None,
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
        filters: RetrievalFilters | None = None,
        precomputed_bm25_items: list[RetrievedItem] | None = None,
    ) -> tuple[list[RetrievedItem], dict[str, Any]]:
        """Run hybrid retrieval and return (fused_items, stage_diagnostics)."""
        k_bm25 = bm25_top_k if bm25_top_k is not None else self.bm25_top_k
        k_dense = dense_top_k if dense_top_k is not None else self.dense_top_k
        k_rrf = rrf_k if rrf_k is not None else self.rrf_k
        w_bm25 = bm25_weight if bm25_weight is not None else self.bm25_weight
        w_dense = dense_weight if dense_weight is not None else self.dense_weight

        reused = precomputed_bm25_items is not None
        if precomputed_bm25_items is not None:
            bm25_items = list(precomputed_bm25_items[:k_bm25])
            bm25_ms = 0.0
        else:
            bm25_items, bm25_ms = self.bm25_retriever.search_with_timing(
                query,
                limit=k_bm25,
                filters=filters,
            )

        dense_items, dense_ms, device_used = run_dense_channel(
            self.dense_retriever,
            query,
            limit=k_dense,
            filters=filters,
        )

        t_fusion = time.perf_counter()
        fused = reciprocal_rank_fusion(
            {"bm25": bm25_items, "dense": dense_items},
            k=k_rrf,
            weights={"bm25": w_bm25, "dense": w_dense},
            limit=limit,
        )
        fusion_ms = (time.perf_counter() - t_fusion) * 1000.0

        bm25_top1, bm25_margin = compute_score_margin(bm25_items)
        dense_top1, dense_margin = compute_score_margin(dense_items)
        overlap_count, jaccard = compute_overlap(bm25_items, dense_items)

        diag = {
            "bm25_ms": bm25_ms,
            "embed_ms": 0.0,
            "dense_ms": dense_ms,
            "fusion_ms": fusion_ms,
            "device": device_used,
            "used_gpu": "cuda" in device_used.lower(),
            "bm25_candidates": len(bm25_items),
            "dense_candidates": len(dense_items),
            "bm25_top1_score": bm25_top1,
            "bm25_score_margin": bm25_margin,
            "dense_top1_score": dense_top1,
            "dense_score_margin": dense_margin,
            "sparse_dense_overlap_count": overlap_count,
            "sparse_dense_jaccard": jaccard,
            "reused_precomputed_bm25": reused,
        }
        return fused, diag

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        bm25_top_k: int | None = None,
        dense_top_k: int | None = None,
        rrf_k: int | None = None,
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
        filters: RetrievalFilters | None = None,
        precomputed_bm25_items: list[RetrievedItem] | None = None,
    ) -> list[RetrievedItem]:
        """Return top-k hybrid RRF RetrievedItem matches."""
        items, _ = self.search_with_diagnostics(
            query,
            limit=limit,
            bm25_top_k=bm25_top_k,
            dense_top_k=dense_top_k,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            dense_weight=dense_weight,
            filters=filters,
            precomputed_bm25_items=precomputed_bm25_items,
        )
        return items
