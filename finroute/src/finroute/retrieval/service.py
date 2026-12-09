"""Unified router-facing retrieval service for FinRoute."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable

from finroute.core.config import (
    BM25_INDEX_DIR,
    QDRANT_COLLECTION,
    QDRANT_TIMEOUT_SECONDS,
    QDRANT_URL,
    RETRIEVAL_CONFIG,
)
from finroute.core.schemas import (
    RetrievalDiagnostics,
    RetrievalFilters,
    RetrievalRequest,
    RetrievalResponse,
    RetrievedItem,
)
from finroute.retrieval.bm25_retriever import BM25Retriever
from finroute.retrieval.fusion import compute_score_margin
from finroute.retrieval.hybrid_retriever import HybridRetriever, run_dense_channel
from finroute.retrieval.text_processing import detect_query_language


class RetrievalEngine:
    """Single entry point dispatching BM25, Dense, and Hybrid retrieval for the Router."""

    def __init__(
        self,
        *,
        bm25_retriever: BM25Retriever | None = None,
        dense_retriever: Any | None = None,
        hybrid_retriever: HybridRetriever | None = None,
        bm25_index_dir: str | Path | None = None,
        qdrant_url: str | None = None,
        collection: str | None = None,
        qdrant_api_key: str | None = None,
        qdrant_timeout: float = QDRANT_TIMEOUT_SECONDS,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        default_bm25_name = str(RETRIEVAL_CONFIG.get("bm25_index_name", "finroute_chunks"))
        resolved_bm25_dir = (
            Path(bm25_index_dir)
            if bm25_index_dir is not None
            else BM25_INDEX_DIR / default_bm25_name
        )

        self.bm25_retriever = bm25_retriever or BM25Retriever(index_dir=resolved_bm25_dir)
        self._dense_retriever: Any | None = dense_retriever
        self._hybrid_retriever: HybridRetriever | None = hybrid_retriever

        self._qdrant_url = qdrant_url or QDRANT_URL
        self._collection = collection or QDRANT_COLLECTION
        self._qdrant_api_key = qdrant_api_key
        self._qdrant_timeout = qdrant_timeout
        self._model_name = model_name or str(RETRIEVAL_CONFIG.get("embedding_model", "BAAI/bge-m3"))
        self._device = device
        self._batch_size = batch_size

    @property
    def dense_retriever(self) -> Any:
        """Lazily instantiate DenseRetriever only when dense or hybrid runs."""
        if self._dense_retriever is None:
            from finroute.retrieval.dense import DenseRetriever

            self._dense_retriever = DenseRetriever(
                model_name=self._model_name,
                device=self._device,
                batch_size=self._batch_size,
                qdrant_url=self._qdrant_url,
                collection=self._collection,
                qdrant_api_key=self._qdrant_api_key,
                timeout_seconds=self._qdrant_timeout,
            )
        return self._dense_retriever

    @property
    def hybrid_retriever(self) -> HybridRetriever:
        """Lazily construct HybridRetriever without triggering DenseRetriever on BM25-only runs."""
        if self._hybrid_retriever is None:
            self._hybrid_retriever = HybridRetriever(
                bm25_retriever=self.bm25_retriever,
                dense_retriever=self.dense_retriever,
                bm25_top_k=int(RETRIEVAL_CONFIG.get("bm25_top_k", 20)),
                dense_top_k=int(RETRIEVAL_CONFIG.get("dense_top_k", 20)),
                rrf_k=int(RETRIEVAL_CONFIG.get("rrf_k", 60)),
                bm25_weight=float(RETRIEVAL_CONFIG.get("bm25_weight", 1.0)),
                dense_weight=float(RETRIEVAL_CONFIG.get("dense_weight", 1.0)),
            )
        return self._hybrid_retriever

    def retrieve(
        self,
        request: RetrievalRequest,
        *,
        precomputed_bm25_items: list[RetrievedItem] | None = None,
    ) -> RetrievalResponse:
        """Execute the requested retrieval strategy and return results with diagnostics."""
        if not request.query or not request.query.strip():
            raise ValueError("query must not be empty")

        query_lang = detect_query_language(request.query)
        t_total = time.perf_counter()

        if request.strategy == "bm25":
            items, bm25_ms = self.bm25_retriever.search_with_timing(
                request.query,
                limit=request.limit,
                filters=request.filters,
            )
            top1, margin = compute_score_margin(items)
            total_ms = (time.perf_counter() - t_total) * 1000.0
            diagnostics = RetrievalDiagnostics(
                strategy="bm25",
                query_language=query_lang,
                total_ms=total_ms,
                bm25_ms=bm25_ms,
                device="cpu",
                used_gpu=False,
                bm25_candidates=len(items),
                bm25_top1_score=top1,
                bm25_score_margin=margin,
            )
            return RetrievalResponse(
                query=request.query,
                strategy="bm25",
                items=items,
                diagnostics=diagnostics,
            )

        if request.strategy == "dense":
            items, dense_ms, device_used = run_dense_channel(
                self.dense_retriever,
                request.query,
                limit=request.limit,
                filters=request.filters,
            )
            top1, margin = compute_score_margin(items)
            total_ms = (time.perf_counter() - t_total) * 1000.0
            diagnostics = RetrievalDiagnostics(
                strategy="dense",
                query_language=query_lang,
                total_ms=total_ms,
                dense_ms=dense_ms,
                device=device_used,
                used_gpu="cuda" in device_used.lower(),
                dense_candidates=len(items),
                dense_top1_score=top1,
                dense_score_margin=margin,
            )
            return RetrievalResponse(
                query=request.query,
                strategy="dense",
                items=items,
                diagnostics=diagnostics,
            )

        if request.strategy == "hybrid":
            items, diag_map = self.hybrid_retriever.search_with_diagnostics(
                request.query,
                limit=request.limit,
                bm25_top_k=request.bm25_top_k,
                dense_top_k=request.dense_top_k,
                rrf_k=request.rrf_k,
                bm25_weight=request.bm25_weight,
                dense_weight=request.dense_weight,
                filters=request.filters,
                precomputed_bm25_items=precomputed_bm25_items,
            )
            total_ms = (time.perf_counter() - t_total) * 1000.0
            diagnostics = RetrievalDiagnostics(
                strategy="hybrid",
                query_language=query_lang,
                total_ms=total_ms,
                **diag_map,
            )
            return RetrievalResponse(
                query=request.query,
                strategy="hybrid",
                items=items,
                diagnostics=diagnostics,
            )

        raise ValueError(f"Unsupported retrieval strategy: {request.strategy!r}")

    def escalate_to_hybrid(
        self,
        request: RetrievalRequest,
        bm25_response: RetrievalResponse,
    ) -> RetrievalResponse:
        """Escalate a first-pass BM25 response to hybrid RRF without re-running BM25."""
        hybrid_request = request.model_copy(update={"strategy": "hybrid"})
        return self.retrieve(hybrid_request, precomputed_bm25_items=bm25_response.items)

    def profile_query(
        self,
        query: str,
        *,
        strategies: Iterable[str] = ("bm25", "dense", "hybrid"),
        limit: int = 5,
        bm25_top_k: int = 20,
        dense_top_k: int = 20,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        filters: RetrievalFilters | None = None,
    ) -> dict[str, RetrievalResponse]:
        """Run multiple retrieval strategies for offline router training/profiling."""
        responses: dict[str, RetrievalResponse] = {}
        for strategy in strategies:
            req = RetrievalRequest(
                query=query,
                strategy=strategy,  # type: ignore[arg-type]
                limit=limit,
                bm25_top_k=bm25_top_k,
                dense_top_k=dense_top_k,
                rrf_k=rrf_k,
                bm25_weight=bm25_weight,
                dense_weight=dense_weight,
                filters=filters,
            )
            responses[strategy] = self.retrieve(req)
        return responses
