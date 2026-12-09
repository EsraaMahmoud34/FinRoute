"""Qdrant chunk storage for the stores layer.

Chunk identity, payload fields, and point IDs are implemented once in
``finroute.embeddings.vector_store``. This module re-exports that
implementation so indexing and search cannot drift from the embedder.
"""
from finroute.embeddings.vector_store import (
    POINT_NAMESPACE,
    QdrantChunkStore,
    chunk_payload,
    point_id,
    to_retrieved_item,
)

__all__ = [
    "POINT_NAMESPACE",
    "QdrantChunkStore",
    "chunk_payload",
    "point_id",
    "to_retrieved_item",
]
