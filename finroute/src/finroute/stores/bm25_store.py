"""Persistent BM25 lexical store for FinRoute chunk records."""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from finroute.core.schemas import RetrievalFilters, matches_filters
from finroute.retrieval.text_processing import NORMALIZER_VERSION, tokenize_bilingual


def chunk_record_payload(record: dict[str, Any], text: str) -> dict[str, Any]:
    """Create the canonical retrieval payload mirroring QdrantChunkStore."""
    metadata = record["metadata"]
    document = metadata.get("document", {}) if isinstance(metadata.get("document"), dict) else {}
    return {
        "chunk_id": record["chunk_id"],
        "document_id": record["document_id"],
        "language": record["language"],
        "text": text,
        "original_text": record["original_text"],
        "source": metadata.get("source"),
        "title": document.get("title"),
        "page_numbers": metadata.get("page_numbers", []),
        "char_start": metadata.get("char_start"),
        "char_end": metadata.get("char_end"),
        "section_hierarchy": metadata.get("section_hierarchy", []),
        "metadata": metadata,
    }


def _validate_and_prepare(
    records: list[dict[str, Any]],
    *,
    text_field: str = "contextualized_text",
) -> list[tuple[dict[str, Any], str]]:
    """Validate chunk records consistently with Embedder.embed_chunk_records."""
    validated: list[tuple[dict[str, Any], str]] = []
    seen_ids: set[str] = set()
    for row_number, record in enumerate(records, 1):
        for field_name in ("document_id", "chunk_id", "language", "original_text", "metadata"):
            if field_name not in record:
                raise ValueError(f"Chunk record {row_number}: missing {field_name}")
        if not isinstance(record["document_id"], str) or not record["document_id"]:
            raise ValueError(f"Chunk record {row_number}: invalid document_id")
        if not isinstance(record["chunk_id"], str) or not record["chunk_id"]:
            raise ValueError(f"Chunk record {row_number}: invalid chunk_id")
        if record["chunk_id"] in seen_ids:
            raise ValueError(f"Chunk record {row_number}: duplicate chunk_id {record['chunk_id']}")
        seen_ids.add(record["chunk_id"])
        if record["language"] not in {"ar", "en"}:
            raise ValueError(f"Chunk record {row_number}: language must be 'ar' or 'en'")
        if not isinstance(record["original_text"], str) or not record["original_text"].strip():
            raise ValueError(f"Chunk record {row_number}: original_text must be non-empty")
        if not isinstance(record["metadata"], dict):
            raise ValueError(f"Chunk record {row_number}: metadata must be an object")

        candidate = record.get(text_field)
        text = candidate if isinstance(candidate, str) and candidate.strip() else record["original_text"]
        validated.append((record, text))
    return validated


def load_chunk_jsonl(chunks_path: str | Path) -> list[dict[str, Any]]:
    """Load chunk JSONL records with strict line-level validation."""
    path = Path(chunks_path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Chunk record at line {line_number} must be an object")
            records.append(record)
    if not records:
        raise ValueError(f"No chunk records found in {path}")
    return records


class BM25ChunkStore:
    """In-memory and disk-persisted BM25Okapi store for FinRoute chunk records."""

    INDEX_FILENAME = "bm25_index.pkl"
    MANIFEST_FILENAME = "manifest.json"

    def __init__(
        self,
        *,
        corpus_tokens: list[list[str]],
        payloads: list[dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
        text_field: str = "contextualized_text",
        normalizer_version: str = NORMALIZER_VERSION,
        source_chunks_path: str | None = None,
        index_dir: Path | None = None,
    ) -> None:
        if len(corpus_tokens) != len(payloads):
            raise ValueError("corpus_tokens and payloads must have the same length")
        if not payloads:
            raise ValueError("Cannot build BM25ChunkStore from empty payloads")
        if k1 <= 0 or not (0.0 <= b <= 1.0):
            raise ValueError("BM25 requires k1 > 0 and 0 <= b <= 1")

        self.corpus_tokens = corpus_tokens
        self.payloads = payloads
        self.k1 = float(k1)
        self.b = float(b)
        self.text_field = text_field
        self.normalizer_version = normalizer_version
        self.source_chunks_path = source_chunks_path
        self.index_dir = index_dir
        self.bm25 = BM25Okapi(corpus_tokens, k1=self.k1, b=self.b)

    @classmethod
    def build_from_records(
        cls,
        records: list[dict[str, Any]],
        *,
        text_field: str = "contextualized_text",
        k1: float = 1.5,
        b: float = 0.75,
        source_chunks_path: str | None = None,
    ) -> "BM25ChunkStore":
        """Validate chunk records, tokenize text, and construct BM25ChunkStore."""
        prepared = _validate_and_prepare(records, text_field=text_field)
        payloads: list[dict[str, Any]] = []
        corpus_tokens: list[list[str]] = []
        for record, text in prepared:
            payloads.append(chunk_record_payload(record, text))
            corpus_tokens.append(tokenize_bilingual(text))
        return cls(
            corpus_tokens=corpus_tokens,
            payloads=payloads,
            k1=k1,
            b=b,
            text_field=text_field,
            normalizer_version=NORMALIZER_VERSION,
            source_chunks_path=source_chunks_path,
        )

    @classmethod
    def build_from_jsonl(
        cls,
        chunks_path: str | Path,
        *,
        text_field: str = "contextualized_text",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> "BM25ChunkStore":
        """Load chunk JSONL and construct a BM25ChunkStore."""
        path = Path(chunks_path)
        records = load_chunk_jsonl(path)
        return cls.build_from_records(
            records,
            text_field=text_field,
            k1=k1,
            b=b,
            source_chunks_path=str(path),
        )

    def save(self, index_dir: str | Path) -> dict[str, Any]:
        """Persist BM25 index and human-readable manifest to index_dir."""
        target = Path(index_dir)
        target.mkdir(parents=True, exist_ok=True)
        index_path = target / self.INDEX_FILENAME
        manifest_path = target / self.MANIFEST_FILENAME

        state = {
            "corpus_tokens": self.corpus_tokens,
            "payloads": self.payloads,
            "k1": self.k1,
            "b": self.b,
            "text_field": self.text_field,
            "normalizer_version": self.normalizer_version,
            "source_chunks_path": self.source_chunks_path,
        }
        with index_path.open("wb") as stream:
            pickle.dump(state, stream, protocol=pickle.HIGHEST_PROTOCOL)

        index_bytes = index_path.stat().st_size
        manifest = {
            "chunk_count": len(self.payloads),
            "vocab_size": len(self.bm25.idf),
            "text_field": self.text_field,
            "normalizer_version": self.normalizer_version,
            "k1": self.k1,
            "b": self.b,
            "source_chunks_path": self.source_chunks_path,
            "index_bytes": index_bytes,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        self.index_dir = target
        return manifest

    @classmethod
    def load(cls, index_dir: str | Path) -> "BM25ChunkStore":
        """Load a persisted BM25ChunkStore from disk and check normalizer compatibility."""
        target = Path(index_dir)
        index_path = target / cls.INDEX_FILENAME
        manifest_path = target / cls.MANIFEST_FILENAME
        if not index_path.is_file():
            raise FileNotFoundError(f"BM25 index file not found: {index_path}")
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            found_ver = manifest.get("normalizer_version")
            if found_ver and found_ver != NORMALIZER_VERSION:
                raise ValueError(
                    f"BM25 index normalizer mismatch: expected {NORMALIZER_VERSION!r}, got {found_ver!r}. "
                    "Rebuild the BM25 index."
                )

        with index_path.open("rb") as stream:
            state = pickle.load(stream)

        if state.get("normalizer_version") != NORMALIZER_VERSION:
            raise ValueError(
                f"BM25 pickle normalizer mismatch: expected {NORMALIZER_VERSION!r}, "
                f"got {state.get('normalizer_version')!r}. Rebuild the BM25 index."
            )

        return cls(
            corpus_tokens=state["corpus_tokens"],
            payloads=state["payloads"],
            k1=state.get("k1", 1.5),
            b=state.get("b", 0.75),
            text_field=state.get("text_field", "contextualized_text"),
            normalizer_version=state["normalizer_version"],
            source_chunks_path=state.get("source_chunks_path"),
            index_dir=target,
        )

    def count(self) -> int:
        """Return total number of indexed chunk records."""
        return len(self.payloads)

    def vocab_size(self) -> int:
        """Return number of distinct terms in the BM25 vocabulary."""
        return len(self.bm25.idf)

    def disk_size_bytes(self) -> int:
        """Return serialized index size on disk in bytes (0 if unsaved)."""
        if self.index_dir is None:
            return 0
        total = 0
        for name in (self.INDEX_FILENAME, self.MANIFEST_FILENAME):
            file_path = self.index_dir / name
            if file_path.is_file():
                total += file_path.stat().st_size
        return total

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        filters: RetrievalFilters | None = None,
    ) -> list[dict[str, Any]]:
        """Score query against BM25 index with pre-retrieval filtering and return top-k hits."""
        if not query or not query.strip():
            raise ValueError("Cannot search with an empty query")
        if limit < 1:
            raise ValueError("limit must be positive")

        query_tokens = tokenize_bilingual(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        candidates: list[tuple[float, str, dict[str, Any]]] = []
        for idx, score in enumerate(scores):
            val = float(score)
            if val <= 0.0:
                continue
            payload = self.payloads[idx]
            if not matches_filters(payload, filters):
                continue
            candidates.append((val, str(payload["chunk_id"]), payload))

        candidates.sort(key=lambda item: (-item[0], item[1]))
        return [
            {"score": score, "payload": dict(payload)}
            for score, _, payload in candidates[:limit]
        ]
