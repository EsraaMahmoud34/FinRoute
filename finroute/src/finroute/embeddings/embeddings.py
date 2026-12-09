"""
BGE-M3 Embeddings Module
========================
Minimal, production-ready embedding generation using BAAI/bge-m3.

BGE-M3 natively supports Arabic + English and produces:
  • Dense  embeddings (1024-d) — for vector DB cosine search
  • Sparse embeddings (lexical weights) — for hybrid / keyword fallback
  • ColBERT embeddings (token-level)  — for late interaction reranking

Usage:
    from finroute.embeddings.embeddings import Embedder

    emb = Embedder()                       # loads model once
    results = emb.encode(["النص هنا"])     # list of strings → EmbeddingResult list

The module can also consume the stable JSONL chunk contract produced by
``finroute.chunking``.  Use that path for retrieval indexing:
chunk IDs, source text, and chunk metadata are retained unchanged.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from finroute.core.registry import register
from finroute.core.schemas import ChunkRecord

from FlagEmbedding import BGEM3FlagModel

logger = logging.getLogger(__name__)

# ─── Configuration ───────────────────────────────────────────────────
MODEL_NAME = "BAAI/bge-m3"
DEFAULT_BATCH_SIZE = 16
MAX_LENGTH = 8192          # BGE-M3 supports up to 8192 tokens
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def _snapshot_with_weights(repo_dir: Path) -> Path | None:
    ref = repo_dir / "refs" / "main"
    candidates: list[Path] = []
    if ref.is_file():
        candidates.append(repo_dir / "snapshots" / ref.read_text(encoding="utf-8").strip())
    snapshots = repo_dir / "snapshots"
    if snapshots.is_dir():
        candidates.extend(path for path in sorted(snapshots.iterdir()) if path.is_dir())
    for snapshot in candidates:
        if any((snapshot / name).is_file() for name in _WEIGHT_FILES):
            return snapshot
    return None


def local_model_snapshot(model_name: str, cache_roots: list[Path] | None = None) -> Path | None:
    """Return a local Hugging Face snapshot that already contains this model's weights."""
    direct = Path(model_name)
    if direct.is_dir() and any((direct / name).is_file() for name in _WEIGHT_FILES):
        return direct
    if model_name.count("/") != 1:
        return None
    folder = "models--" + model_name.replace("/", "--")
    if cache_roots is None:
        cache_roots = []
        hub_cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
        if hub_cache:
            cache_roots.append(Path(hub_cache))
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            cache_roots.append(Path(hf_home) / "hub")
        from finroute.core.config import PROJECT_ROOT

        cache_roots.append(PROJECT_ROOT.parent / "model_cache" / "hub")
        cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    seen: set[str] = set()
    for root in cache_roots:
        key = str(root).casefold()
        if key in seen:
            continue
        seen.add(key)
        snapshot = _snapshot_with_weights(root / folder)
        if snapshot is not None:
            return snapshot
    return None


# ─── Data classes ────────────────────────────────────────────────────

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


# ─── Embedder ────────────────────────────────────────────────────────

class Embedder:
    """Thin wrapper around FlagEmbedding's BGEM3FlagModel."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        use_fp16: bool = True,
        device: Optional[str] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_length: int = MAX_LENGTH,
        return_sparse: bool = True,
        return_colbert: bool = False,
    ):
        """
        Args:
            model_name:      HuggingFace model id or local path.
            use_fp16:        Half-precision — faster on GPU, fine for search.
            device:          "cuda", "cpu", or None (auto-detect).
            batch_size:      Texts per forward pass.
            max_length:      Max token length (BGE-M3 handles up to 8192).
            return_sparse:   Include lexical sparse vectors (for hybrid search).
            return_colbert:  Include ColBERT token-level vectors (heavier).
        """
        local_snapshot = local_model_snapshot(model_name)
        if local_snapshot is not None:
            logger.info("Loading %s from local snapshot %s", model_name, local_snapshot)
            model_name = str(local_snapshot)
        else:
            logger.info("Loading %s …", model_name)
        model_cls = BGEM3FlagModel
        if model_cls is None:
            try:
                from FlagEmbedding import BGEM3FlagModel as model_cls
            except ImportError as error:
                raise RuntimeError(
                    'FlagEmbedding is not installed. Run `pip install -e ".[retrieval]"` from `finroute/`.'
                ) from error
        # Half precision is only valid on CUDA. An omitted device follows the
        # machine, so a CPU-only run does not request fp16 and fail at load.
        on_cpu = device == "cpu"
        if device is None and use_fp16:
            try:
                import torch
            except ImportError:
                on_cpu = True
            else:
                on_cpu = not torch.cuda.is_available()
        effective_fp16 = use_fp16 and not on_cpu
        self.model = model_cls(
            model_name,
            use_fp16=effective_fp16,
            device=device,
        )
        self.batch_size = batch_size
        self.max_length = max_length
        self.return_sparse = return_sparse
        self.return_colbert = return_colbert
        logger.info("Model ready.")

    # ── Core encode ──────────────────────────────────────────────────

    def encode(self, texts: list[str]) -> list[EmbeddingResult]:
        """
        Encode a list of strings → list of EmbeddingResult.

        Handles batching internally via FlagEmbedding.
        """
        if not texts:
            return []

        output = self.model.encode(
            texts,
            batch_size=self.batch_size,
            max_length=self.max_length,
            return_dense=True,
            return_sparse=self.return_sparse,
            return_colbert_vecs=self.return_colbert,
        )

        results: list[EmbeddingResult] = []

        for i, text in enumerate(texts):
            dense = output["dense_vecs"][i].tolist()

            sparse = {}
            if self.return_sparse and output.get("lexical_weights"):
                # FlagEmbedding returns {token_id: weight} per text
                raw = output["lexical_weights"][i]
                sparse = {int(k): float(v) for k, v in raw.items()}

            colbert = None
            if self.return_colbert and output.get("colbert_vecs") is not None:
                colbert = output["colbert_vecs"][i].tolist()

            results.append(EmbeddingResult(
                text=text,
                dense=dense,
                sparse=sparse,
                colbert=colbert,
            ))

        return results

    def encode_single(self, text: str) -> EmbeddingResult:
        """Convenience: embed one string."""
        return self.encode([text])[0]

    def embed_chunk_records(
        self,
        records: Sequence[dict[str, Any] | ChunkRecord],
        *,
        text_field: str = "contextualized_text",
    ) -> list[ChunkEmbedding]:
        """Embed chunk records without changing their chunking identity.

        The baseline chunk file contains ``original_text`` only.  A
        contextualized chunk file additionally contains ``contextualized_text``.
        We prefer the requested field when it is a non-empty string and fall
        back to ``original_text`` so both files use the same ingestion route.
        """
        if not records:
            return []

        validated: list[tuple[dict[str, Any], str]] = []
        seen_ids: set[str] = set()
        for row_number, raw in enumerate(records, 1):
            record = raw.model_dump() if isinstance(raw, ChunkRecord) else raw
            if not isinstance(record, dict):
                raise ValueError(f"Chunk record {row_number}: must be a dict or ChunkRecord")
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

        encoded = self.encode([text for _, text in validated])
        if len(encoded) != len(validated):
            raise RuntimeError("Embedding model returned a different number of vectors than chunk records")

        return [
            ChunkEmbedding(
                document_id=record["document_id"],
                chunk_id=record["chunk_id"],
                language=record["language"],
                text=text,
                original_text=record["original_text"],
                metadata=record["metadata"],
                dense=embedding.dense,
                sparse=embedding.sparse,
                colbert=embedding.colbert,
            )
            for (record, text), embedding in zip(validated, encoded)
        ]

    def embed_chunks_jsonl(
        self,
        chunks_path: str | Path,
        *,
        text_field: str = "contextualized_text",
    ) -> list[ChunkEmbedding]:
        """Load and embed a baseline or contextualized chunk JSONL file."""
        chunks_path = Path(chunks_path)
        records: list[dict] = []
        with chunks_path.open("r", encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON in {chunks_path} at line {line_number}") from error
                if not isinstance(record, dict):
                    raise ValueError(f"Chunk record at line {line_number} must be an object")
                records.append(record)
        return self.embed_chunk_records(records, text_field=text_field)

    # ── FinRoute JSON helpers ────────────────────────────────────────

    def embed_document(self, json_path: str | Path) -> list[BlockEmbedding]:
        """
        Read a FinRoute schema JSON, extract text from every block,
        and return embeddings for each block.

        Blocks with no meaningful text (figures, empty blocks) are skipped.
        Table blocks use their HTML converted to plain text for embedding.
        """
        json_path = Path(json_path)

        with open(json_path, "r", encoding="utf-8") as f:
            doc = json.load(f)

        # Collect (metadata, text) pairs
        entries: list[tuple[int, int, str, str]] = []  # page, idx, type, text

        for page in doc.get("pages", []):
            page_no = page["page_no"]

            for idx, block in enumerate(page.get("blocks", [])):
                text = _extract_block_text(block)
                if not text or len(text.strip()) < 3:
                    continue
                entries.append((page_no, idx, block["type"], text))

        if not entries:
            logger.warning("No embeddable text in %s", json_path.name)
            return []

        # Batch-encode all texts at once
        texts = [e[3] for e in entries]
        emb_results = self.encode(texts)

        # Zip back with metadata
        block_embeddings: list[BlockEmbedding] = []

        for (page_no, idx, btype, text), emb in zip(entries, emb_results):
            block_embeddings.append(BlockEmbedding(
                page_no=page_no,
                block_index=idx,
                block_type=btype,
                text=text,
                dense=emb.dense,
                sparse=emb.sparse,
                colbert=emb.colbert,
            ))

        logger.info(
            "Embedded %d blocks from %s", len(block_embeddings), json_path.name
        )
        return block_embeddings



@register("embedder", "bge_m3")
class BGEM3Embedder:
    """Protocol-compliant dense embedder registered under ``('embedder', 'bge_m3')``."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("return_sparse", False)
        kwargs.setdefault("return_colbert", False)
        self.embedder = Embedder(**kwargs)

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode texts into 1024-d dense vectors matching ``BaseEmbedder``."""
        return [result.dense for result in self.embedder.encode(texts)]




def _extract_block_text(block: dict) -> str:
    """Pull the best plain-text representation from a FinRoute block."""
    btype = block.get("type", "")

    if btype == "table":
        html = block.get("table", {}).get("html", "")
        return _html_to_plain(html)

    if btype == "figure":
        fig = block.get("figure", {})
        parts = []
        desc = fig.get("description", "")
        if desc:
            parts.append(desc)
        for vt in fig.get("visible_text", []):
            parts.append(vt)
        return " ".join(parts)

    if btype == "equation":
        return block.get("latex", "")

    return block.get("text", "")


def _html_to_plain(html: str) -> str:
    """Minimal HTML → text (strip tags, keep cell content)."""
    from html.parser import HTMLParser

    class _Strip(HTMLParser):
        def __init__(self):
            super().__init__()
            self.parts: list[str] = []

        def handle_data(self, data: str):
            self.parts.append(data)

    parser = _Strip()
    parser.feed(html)
    return " ".join(parser.parts)
