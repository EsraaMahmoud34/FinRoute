"""Canonical data contracts and protocols for FinRoute."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


def make_page_id(source: str, page_no: int) -> str:
    """Build Option 1 hybrid page_id from source path and 1-based page number."""
    normalized = source.replace("\\", "/").removesuffix(".json").removesuffix(".pdf")
    return f"{normalized}/page_{int(page_no)}.pdf"


class ChunkRecord(BaseModel):
    document_id: str
    chunk_id: str
    language: str
    original_text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    generated_context: str | None = None
    contextualized_text: str | None = None

    @property
    def page_ids(self) -> list[str]:
        src = str(self.metadata.get("source", ""))
        return [make_page_id(src, p) for p in self.metadata.get("page_numbers", [])]


class RetrievedItem(BaseModel):
    chunk_id: str
    document_id: str
    score: float
    source: str
    page_numbers: list[int] = Field(default_factory=list)
    page_ids: list[str] = Field(default_factory=list)
    original_text: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class BaseChunker(Protocol):
    def chunk_document(self, doc: dict[str, Any]) -> list[ChunkRecord]: ...


@runtime_checkable
class BaseEmbedder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


@runtime_checkable
class BaseRetriever(Protocol):
    def search(self, query: str, *, limit: int = 5) -> list[RetrievedItem]: ...
