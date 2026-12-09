"""BM25 sparse retriever registered under ('retriever', 'bm25')."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from finroute.core.registry import register
from finroute.core.schemas import RetrievalFilters, RetrievedItem, make_page_id

if TYPE_CHECKING:
    from finroute.stores.bm25_store import BM25ChunkStore


def payload_to_retrieved_item(
    payload: dict[str, Any],
    score: float,
    *,
    retrieval_method: str,
    channel_scores: dict[str, float] | None = None,
    channel_ranks: dict[str, int] | None = None,
) -> RetrievedItem:
    """Convert a store search payload into a canonical RetrievedItem with page_ids."""
    source = str(payload.get("source") or "")
    raw_pages = payload.get("page_numbers") or []
    page_numbers = [int(p) for p in raw_pages]
    page_ids = [make_page_id(source, p) for p in page_numbers] if source else []

    metadata = payload.get("metadata")
    meta_dict = dict(metadata) if isinstance(metadata, dict) else {}
    title = payload.get("title")
    if title is None and isinstance(meta_dict.get("document"), dict):
        title = meta_dict["document"].get("title")

    return RetrievedItem(
        chunk_id=str(payload["chunk_id"]),
        document_id=str(payload["document_id"]),
        score=float(score),
        source=source,
        page_numbers=page_numbers,
        page_ids=page_ids,
        original_text=str(payload.get("original_text") or ""),
        metadata=meta_dict,
        title=str(title) if title is not None else None,
        retrieval_method=retrieval_method,
        channel_scores=dict(channel_scores or {}),
        channel_ranks=dict(channel_ranks or {}),
    )


@register("retriever", "bm25")
class BM25Retriever:
    """Lexical BM25 retriever backed by a persistent BM25ChunkStore."""

    def __init__(
        self,
        store: BM25ChunkStore | None = None,
        *,
        index_dir: str | Path | None = None,
    ) -> None:
        if store is not None:
            self._store: BM25ChunkStore | None = store
        else:
            self._store = None
        self._index_dir = Path(index_dir) if index_dir is not None else None

    @property
    def store(self) -> "BM25ChunkStore":
        """Lazily load BM25ChunkStore from index_dir if not injected directly."""
        if self._store is None:
            if self._index_dir is None:
                raise ValueError("BM25Retriever requires either 'store' or 'index_dir'")
            from finroute.stores.bm25_store import BM25ChunkStore

            self._store = BM25ChunkStore.load(self._index_dir)
        return self._store

    def search_with_timing(
        self,
        query: str,
        *,
        limit: int = 5,
        filters: RetrievalFilters | None = None,
    ) -> tuple[list[RetrievedItem], float]:
        """Run BM25 search and return (RetrievedItem list, elapsed_ms)."""
        t0 = time.perf_counter()
        raw_hits = self.store.search(query, limit=limit, filters=filters)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        items = [
            payload_to_retrieved_item(
                hit["payload"],
                float(hit["score"]),
                retrieval_method="bm25",
                channel_scores={"bm25": float(hit["score"])},
                channel_ranks={"bm25": rank},
            )
            for rank, hit in enumerate(raw_hits, 1)
        ]
        return items, elapsed_ms

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedItem]:
        """Return top-k RetrievedItem matches using BM25."""
        items, _ = self.search_with_timing(query, limit=limit, filters=filters)
        return items
