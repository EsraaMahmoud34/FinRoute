"""Persistent Qdrant storage for FinRoute chunk embeddings.

The embedding stage is deliberately separate from storage.  This adapter keeps
the frozen ``chunk_id`` in each Qdrant payload and derives a repeatable UUID for
the Qdrant point ID, so re-indexing upserts the same records instead of creating
duplicates.
"""
from __future__ import annotations

import uuid
from collections.abc import Iterable
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embedding.embeddings import ChunkEmbedding


POINT_NAMESPACE = uuid.UUID("3b8d2a08-64af-4d14-80ac-b5a2c22d7fe3")


def point_id(chunk_id: str) -> str:
    """Return Qdrant's stable UUID point ID for a frozen chunk ID."""
    return str(uuid.uuid5(POINT_NAMESPACE, chunk_id))


def chunk_payload(chunk: ChunkEmbedding) -> dict[str, Any]:
    """Create the retrieval payload while retaining source identity and text."""
    metadata = chunk.metadata
    document = metadata.get("document", {}) if isinstance(metadata.get("document"), dict) else {}
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "language": chunk.language,
        "text": chunk.text,
        "original_text": chunk.original_text,
        "source": metadata.get("source"),
        "title": document.get("title"),
        "page_numbers": metadata.get("page_numbers", []),
        "char_start": metadata.get("char_start"),
        "char_end": metadata.get("char_end"),
        "section_hierarchy": metadata.get("section_hierarchy", []),
        "metadata": metadata,
    }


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
                "Qdrant support is not installed. Run `pip install -r requirements.txt`."
            ) from error
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        # Qdrant's Python client has a short default REST timeout.  Collection
        # creation can legitimately take longer while a Docker/WSL volume is
        # first initialized, so use an explicit, configurable timeout.
        self.client = QdrantClient(url=url, api_key=api_key, timeout=timeout_seconds)
        self.collection = collection

    def ensure_collection(self, vector_size: int, *, recreate: bool = False) -> None:
        """Create the collection once, or intentionally replace it."""
        if vector_size <= 0:
            raise ValueError("vector_size must be positive")
        from qdrant_client.models import Distance, VectorParams

        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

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

    def search(self, dense_vector: list[float], *, limit: int = 5) -> list[dict[str, Any]]:
        """Return the nearest chunks and their retrieval payloads by cosine score."""
        if not dense_vector:
            raise ValueError("Cannot search with an empty dense vector")
        if limit < 1:
            raise ValueError("limit must be positive")
        response = self.client.query_points(
            collection_name=self.collection,
            query=dense_vector,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [
            {"score": float(point.score), "payload": dict(point.payload or {})}
            for point in response.points
        ]
