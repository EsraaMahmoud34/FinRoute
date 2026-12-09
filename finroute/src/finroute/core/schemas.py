"""Canonical data contracts and protocols for FinRoute."""

from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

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
    title: str | None = None
    retrieval_method: str = ""
    channel_scores: dict[str, float] = Field(default_factory=dict)
    channel_ranks: dict[str, int] = Field(default_factory=dict)


class RetrievalFilters(BaseModel):
    """Pre-retrieval metadata access/scope filters."""

    languages: list[str] | None = None
    document_ids: list[str] | None = None
    categories: list[str] | None = None
    sources: list[str] | None = None


def matches_filters(payload: dict[str, Any], filters: RetrievalFilters | None) -> bool:
    """Return True if a chunk payload satisfies all non-None pre-retrieval filters."""
    if filters is None:
        return True
    if filters.languages is not None:
        allowed_langs = {lang.casefold() for lang in filters.languages}
        if str(payload.get("language") or "").casefold() not in allowed_langs:
            return False
    if filters.document_ids is not None:
        if str(payload.get("document_id") or "") not in set(filters.document_ids):
            return False
    if filters.sources is not None:
        norm_sources = {s.replace("\\", "/").casefold() for s in filters.sources}
        src = str(payload.get("source") or "").replace("\\", "/").casefold()
        if src not in norm_sources:
            return False
    if filters.categories is not None:
        allowed_cats = {c.casefold() for c in filters.categories}
        metadata = payload.get("metadata") or {}
        cat = ""
        if isinstance(metadata, dict):
            doc = metadata.get("document") or {}
            if isinstance(doc, dict) and doc.get("category"):
                cat = str(doc["category"])
        if not cat:
            src = str(payload.get("source") or "").replace("\\", "/")
            cat = src.split("/", 1)[0] if "/" in src else ""
        if cat.casefold() not in allowed_cats:
            return False
    return True


class RetrievalRequest(BaseModel):
    """Unified query request contract consumed by RetrievalEngine and the Router."""

    query: str
    strategy: Literal["bm25", "dense", "hybrid"] = "hybrid"
    limit: int = Field(default=5, ge=1)
    bm25_top_k: int = Field(default=20, ge=1)
    dense_top_k: int = Field(default=20, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    bm25_weight: float = Field(default=1.0, ge=0.0)
    dense_weight: float = Field(default=1.0, ge=0.0)
    filters: RetrievalFilters | None = None


class RetrievalDiagnostics(BaseModel):
    """Latency, compute, and first-pass agreement/margin signals for routing & evaluation."""

    strategy: str
    query_language: Literal["ar", "en", "mixed"] = "en"
    total_ms: float = 0.0
    bm25_ms: float = 0.0
    embed_ms: float = 0.0
    dense_ms: float = 0.0
    fusion_ms: float = 0.0
    device: str = "cpu"
    used_gpu: bool = False
    bm25_candidates: int = 0
    dense_candidates: int = 0
    bm25_top1_score: float | None = None
    bm25_score_margin: float | None = None
    dense_top1_score: float | None = None
    dense_score_margin: float | None = None
    sparse_dense_overlap_count: int | None = None
    sparse_dense_jaccard: float | None = None
    reused_precomputed_bm25: bool = False


class RetrievalResponse(BaseModel):
    """Unified retrieval response pairing ranked items with router diagnostics."""

    query: str
    strategy: str
    items: list[RetrievedItem] = Field(default_factory=list)
    diagnostics: RetrievalDiagnostics


@runtime_checkable
class BaseChunker(Protocol):
    def chunk_document(self, doc: dict[str, Any]) -> list[ChunkRecord]: ...


@runtime_checkable
class BaseEmbedder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


@runtime_checkable
class BaseRetriever(Protocol):
    def search(self, query: str, *, limit: int = 5) -> list[RetrievedItem]: ...
