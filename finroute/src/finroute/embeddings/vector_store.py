"""Persistent Qdrant storage for FinRoute chunk embeddings.

The embedding stage is deliberately separate from storage.  This adapter keeps
the frozen ``chunk_id`` in each Qdrant payload and derives a repeatable UUID for
the Qdrant point ID, so re-indexing upserts the same records instead of creating
duplicates.
"""
from __future__ import annotations

import uuid
from collections.abc import Iterable
from typing import Any

from finroute.core.schemas import RetrievedItem, make_page_id
from finroute.embeddings.embeddings import ChunkEmbedding


POINT_NAMESPACE = uuid.UUID("3b8d2a08-64af-4d14-80ac-b5a2c22d7fe3")


def point_id(chunk_id: str) -> str:
    """Return Qdrant's stable UUID point ID for a frozen chunk ID."""
    return str(uuid.uuid5(POINT_NAMESPACE, chunk_id))


def chunk_payload(chunk: ChunkEmbedding) -> dict[str, Any]:
    """Create the retrieval payload while retaining source identity and text."""
    metadata = chunk.metadata
    document = metadata.get("document", {}) if isinstance(metadata.get("document"), dict) else {}
    source = metadata.get("source")
    page_numbers = metadata.get("page_numbers") or []
    page_ids = (
        [make_page_id(str(source), int(page_no)) for page_no in page_numbers]
        if source
        else []
    )
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "language": chunk.language,
        "text": chunk.text,
        "original_text": chunk.original_text,
        "source": source,
        "title": document.get("title"),
        "page_numbers": page_numbers,
        "page_ids": page_ids,
        "char_start": metadata.get("char_start"),
        "char_end": metadata.get("char_end"),
        "section_hierarchy": metadata.get("section_hierarchy", []),
        "metadata": metadata,
    }


def to_retrieved_item(hit: dict[str, Any]) -> RetrievedItem:
    """Convert a Qdrant search hit dict into a canonical ``RetrievedItem``."""
    payload = hit.get("payload") or {}
    source = str(payload.get("source") or "")
    page_numbers = [int(p) for p in (payload.get("page_numbers") or [])]
    raw_page_ids = payload.get("page_ids")
    if isinstance(raw_page_ids, list) and raw_page_ids:
        page_ids = [str(pid) for pid in raw_page_ids]
    elif source:
        page_ids = [make_page_id(source, page_no) for page_no in page_numbers]
    else:
        page_ids = []

    return RetrievedItem(
        chunk_id=str(payload.get("chunk_id") or ""),
        document_id=str(payload.get("document_id") or ""),
        score=float(hit.get("score", 0.0)),
        source=source,
        page_numbers=page_numbers,
        page_ids=page_ids,
        original_text=str(payload.get("original_text") or ""),
        metadata=dict(payload.get("metadata") or {}),
    )


class QdrantChunkStore:
    """Dense-vector Qdrant collection manager for ``ChunkEmbedding`` objects."""

    def __init__(
        self,
        url: str,
        collection: str,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
    ):
        try:
            from qdrant_client import QdrantClient
        except ImportError as error:
            raise RuntimeError(
                'Qdrant support is not installed. Run `pip install -e ".[retrieval]"` from `finroute/`.'
            ) from error
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        # Qdrant's Python client has a short default REST timeout.  Collection
        # creation can legitimately take longer while a Docker/WSL volume is
        # first initialized, so use an explicit, configurable timeout.
        self.client = QdrantClient(url=url, api_key=api_key, timeout=timeout_seconds)
        self.collection = collection

    def ensure_collection(
        self,
        vector_size: int,
        *,
        recreate: bool = False,
        distance: str = "cosine",
    ) -> None:
        """Create the collection once, or intentionally replace it."""
        if vector_size <= 0:
            raise ValueError("vector_size must be positive")
        from qdrant_client.models import Distance, VectorParams

        distance_map = {
            "cosine": Distance.COSINE,
            "dot": Distance.DOT,
            "euclidean": Distance.EUCLID,
            "euclid": Distance.EUCLID,
        }
        key = distance.strip().lower()
        if key not in distance_map:
            raise ValueError(
                f"Unsupported Qdrant distance {distance!r}. Expected one of: cosine, dot, euclidean"
            )

        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=vector_size, distance=distance_map[key]),
            )

    def collection_distance(self) -> str | None:
        """Return the collection metric: cosine, dot, or euclidean."""
        try:
            info = self.client.get_collection(self.collection)
            vectors = info.config.params.vectors
            dist = getattr(vectors, "distance", None)
            if dist is None:
                return None
            raw = str(getattr(dist, "value", dist)).strip().lower()
            if "cos" in raw:
                return "cosine"
            if "dot" in raw:
                return "dot"
            if "euclid" in raw:
                return "euclidean"
            return raw
        except Exception:
            return None

    def scroll_vectors(
        self,
        *,
        batch_size: int = 256,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch stored vectors and payloads from the collection via Qdrant scroll."""
        query_filter = _build_qdrant_filter(filters) if filters else None
        records: list[dict[str, Any]] = []
        offset: Any = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=query_filter,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for point in points:
                vec = point.vector
                if isinstance(vec, dict):
                    vec = next(iter(vec.values()), [])
                records.append(
                    {
                        "vector": list(vec or []),
                        "payload": dict(point.payload or {}),
                    }
                )
            if next_offset is None or not points:
                break
            offset = next_offset
        return records

    def upsert(self, chunks: Iterable[ChunkEmbedding]) -> int:
        """Upsert embeddings and return the number of stored chunk points."""
        chunk_list = list(chunks)
        if not chunk_list:
            return 0
        expected_size = len(chunk_list[0].dense)
        if expected_size == 0:
            raise ValueError("Cannot store an empty dense vector")
        if any(len(chunk.dense) != expected_size for chunk in chunk_list):
            raise ValueError("All dense vectors in an upsert batch must have the same dimension")

        from qdrant_client.models import PointStruct

        points = [
            PointStruct(id=point_id(chunk.chunk_id), vector=chunk.dense, payload=chunk_payload(chunk))
            for chunk in chunk_list
        ]
        self.client.upsert(collection_name=self.collection, points=points, wait=True)
        return len(points)

    def count(self) -> int:
        """Return the exact number of stored chunk points."""
        return int(self.client.count(collection_name=self.collection, exact=True).count)

    def search(
        self,
        dense_vector: list[float],
        *,
        limit: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return the nearest chunks and their retrieval payloads."""
        if not dense_vector:
            raise ValueError("Cannot search with an empty dense vector")
        if limit < 1:
            raise ValueError("limit must be positive")

        query_kwargs: dict[str, Any] = {
            "collection_name": self.collection,
            "query": dense_vector,
            "limit": limit,
            "with_payload": True,
            "with_vectors": False,
        }
        if filters:
            query_kwargs["query_filter"] = _build_qdrant_filter(filters)

        response = self.client.query_points(**query_kwargs)
        return [
            {"score": float(point.score), "payload": dict(point.payload or {})}
            for point in response.points
        ]

    def search_items(
        self,
        dense_vector: list[float],
        *,
        limit: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedItem]:
        """Return nearest chunks as canonical ``RetrievedItem`` records."""
        return [to_retrieved_item(hit) for hit in self.search(dense_vector, limit=limit, filters=filters)]


def _build_qdrant_filter(filters: dict[str, Any]) -> Any:
    """Convert a {payload_field: value_or_values} dict into a Qdrant Filter."""
    from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

    conditions = []
    for field_name, value in filters.items():
        if isinstance(value, (list, tuple, set)):
            match = MatchAny(any=list(value))
        else:
            match = MatchValue(value=value)
        conditions.append(FieldCondition(key=str(field_name), match=match))
    return Filter(must=conditions)
