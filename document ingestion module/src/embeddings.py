"""
BGE-M3 Embeddings Module
========================
Minimal, production-ready embedding generation using BAAI/bge-m3.

BGE-M3 natively supports Arabic + English and produces:
  • Dense  embeddings (1024-d) — for vector DB cosine search
  • Sparse embeddings (lexical weights) — for hybrid / keyword fallback
  • ColBERT embeddings (token-level)  — for late interaction reranking

Usage:
    from embeddings import Embedder

    emb = Embedder()                       # loads model once
    results = emb.encode(["النص هنا"])     # list of strings → EmbeddingResult list

The module reads text from your FinRoute JSON files so the rest of the
pipeline can call  embed_document(path)  and get everything in one shot.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from FlagEmbedding import BGEM3FlagModel

logger = logging.getLogger(__name__)

# ─── Configuration ───────────────────────────────────────────────────
MODEL_NAME = "BAAI/bge-m3"
DEFAULT_BATCH_SIZE = 16
MAX_LENGTH = 8192          # BGE-M3 supports up to 8192 tokens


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
        logger.info("Loading %s …", model_name)
        self.model = BGEM3FlagModel(
            model_name,
            use_fp16=use_fp16,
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


# ─── Helpers ─────────────────────────────────────────────────────────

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
