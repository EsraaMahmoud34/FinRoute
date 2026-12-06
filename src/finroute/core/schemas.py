"""Existing shared contracts, kept compatible with the frozen JSON records."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Document:
    document_id: str
    content: str
    metadata: dict
    spans: list[dict]

    @property
    def sections(self) -> list[tuple[int, int]]:
        starts = sorted({0, *(s['start'] for s in self.spans if s['block'].get('type') == 'heading')})
        return list(zip(starts, starts[1:] + [len(self.content)]))


@dataclass
class EmbeddingResult:
    """Single text → its embeddings."""
    text: str
    dense: list[float]                              # 1024-d vector
    sparse: dict[int, float] = field(default_factory=dict)  # token-id → weight
    colbert: Optional[list[list[float]]] = None     # token-level vectors


@dataclass
class BlockEmbedding:
    """One document block with its metadata + embedding."""
    page_no: int
    block_index: int
    block_type: str
    text: str
    dense: list[float]
    sparse: dict[int, float] = field(default_factory=dict)
    colbert: Optional[list[list[float]]] = None


@dataclass
class ChunkEmbedding:
    """One stable chunk record paired with its BGE-M3 embeddings.

    ``chunk_id`` is supplied by the chunking stage and must never be
    regenerated here.  ``text`` is the string actually embedded (normally
    ``contextualized_text`` when it exists); ``original_text`` remains the
    authoritative source text returned to users.
    """

    document_id: str
    chunk_id: str
    language: str
    text: str
    original_text: str
    metadata: dict
    dense: list[float]
    sparse: dict[int, float] = field(default_factory=dict)
    colbert: Optional[list[list[float]]] = None


