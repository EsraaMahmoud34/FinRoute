"""Dense retrieval over indexed FinRoute chunks.

A query is embedded with BGE-M3's dense vector only, then matched by cosine
similarity against the Qdrant collection built by ``embedding.index_chunks``. Sparse
weights and ColBERT vectors are not used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class _DenseEmbedder(Protocol):
    def encode_single(self, text: str) -> Any:
        """Return an embedding whose ``dense`` field is the query vector."""


class _DenseStore(Protocol):
    def search(self, dense_vector: list[float], *, limit: int = 5) -> list[dict[str, Any]]:
        """Return nearest points as ``{"score", "payload"}`` records."""


@dataclass(frozen=True)
class DenseHit:
    """One dense-retrieval match, nearest first."""

    rank: int
    score: float
    chunk_id: str
    document_id: str
    original_text: str
    source: str | None
    title: str | None
    page_numbers: list[int]
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": self.score,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "original_text": self.original_text,
            "source": self.source,
            "title": self.title,
            "page_numbers": list(self.page_numbers),
            "payload": self.payload,
        }


def _require_text(payload: dict[str, Any], field: str, rank: int) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Dense hit {rank} is missing {field}")
    return value


def hit_from_match(rank: int, match: dict[str, Any]) -> DenseHit:
    """Map one stored point into a retrieval hit."""
    payload = match.get("payload")
    if not isinstance(payload, dict):
        raise ValueError(f"Dense hit {rank} is missing a payload")
    try:
        score = float(match["score"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Dense hit {rank} is missing a numeric score") from error

    pages = payload.get("page_numbers") or []
    if not isinstance(pages, list) or any(isinstance(page, bool) or not isinstance(page, int) for page in pages):
        raise ValueError(f"Dense hit {rank} has invalid page_numbers")

    source = payload.get("source")
    title = payload.get("title")
    return DenseHit(
        rank=rank,
        score=score,
        chunk_id=_require_text(payload, "chunk_id", rank),
        document_id=_require_text(payload, "document_id", rank),
        original_text=_require_text(payload, "original_text", rank),
        source=source if isinstance(source, str) and source else None,
        title=title if isinstance(title, str) and title else None,
        page_numbers=list(pages),
        payload=dict(payload),
    )


class DenseRetriever:
    """Retrieve chunks by cosine similarity of BGE-M3 dense vectors."""

    def __init__(self, embedder: _DenseEmbedder, store: _DenseStore):
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, *, limit: int = 5) -> list[DenseHit]:
        """Return the nearest indexed chunks for a non-empty Arabic or English query."""
        text = query.strip()
        if not text:
            raise ValueError("query must not be empty")
        if limit < 1:
            raise ValueError("limit must be positive")

        vector = list(self.embedder.encode_single(text).dense)
        if not vector:
            raise ValueError("Query embedding has an empty dense vector")
        matches = self.store.search(vector, limit=limit)
        return [hit_from_match(rank, match) for rank, match in enumerate(matches, 1)]
