"""Unit and contract tests for DenseRetriever, config loading, and search CLI."""

from __future__ import annotations

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import finroute.retrieval  # noqa: F401
from finroute import cli
from finroute.core.config import config_hash, load_config
from finroute.core.registry import get, list_registered
from finroute.core.schemas import BaseRetriever, RetrievedItem
from finroute.retrieval import DenseRetriever, search_chunks
from finroute.stores.vector_store import QdrantChunkStore


class _ProtocolEmbedder:
    """Minimal BaseEmbedder returning list[list[float]]."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(i + 1), 0.5] for i, _ in enumerate(texts)]


@dataclass
class _EmbeddingObj:
    text: str
    dense: list[float]


class _ResultObjectEmbedder:
    """Mimics finroute.embeddings.embeddings.Embedder returning objects with .dense."""

    def encode(self, texts: list[str]) -> list[_EmbeddingObj]:
        return [_EmbeddingObj(text=t, dense=[0.25, 0.75]) for t in texts]


class _FakeStore:
    def __init__(self, matches: list[dict]) -> None:
        self.matches = matches
        self.calls: list[dict] = []

    def search(self, dense_vector: list[float], *, limit: int = 5, filters: dict | None = None) -> list[dict]:
        self.calls.append({"vector": dense_vector, "limit": limit, "filters": filters})
        return list(self.matches)[:limit]


class DenseRetrieverTests(unittest.TestCase):
    def test_registered_and_satisfies_base_retriever_protocol(self) -> None:
        cls = get("retriever", "dense")
        self.assertIs(cls, DenseRetriever)
        self.assertIn("dense", list_registered("retriever")["retriever"])

        retriever = DenseRetriever(embedder=_ProtocolEmbedder(), store=_FakeStore([]))
        self.assertIsInstance(retriever, BaseRetriever)

    def test_search_maps_payload_and_builds_option1_page_ids(self) -> None:
        matches = [
            {
                "score": 0.42,
                "payload": {
                    "chunk_id": "doc1:00000010-00000020:bbb",
                    "document_id": "doc1",
                    "source": "Circulars/test_01.json",
                    "page_numbers": [3],
                    "text": "fallback text",
                    "title": "Circular 1",
                    "language": "en",
                },
            },
            {
                "score": 0.91,
                "payload": {
                    "chunk_id": "doc1:00000000-00000010:aaa",
                    "document_id": "doc1",
                    "source": "banking laws\\cbe_law.json",
                    "page_numbers": [1, 2],
                    "original_text": "شروط ترخيص البنوك",
                    "metadata": {"source": "banking laws\\cbe_law.json", "page_numbers": [1, 2]},
                },
            },
        ]
        embedder = _ProtocolEmbedder()
        store = _FakeStore(matches)
        retriever = DenseRetriever(embedder=embedder, store=store)

        results = retriever.search("شروط الترخيص", limit=5)

        self.assertEqual(embedder.calls, [["شروط الترخيص"]])
        self.assertEqual(store.calls[0]["limit"], 5)
        self.assertIsNone(store.calls[0]["filters"])
        self.assertEqual(len(results), 2)
        self.assertTrue(all(isinstance(item, RetrievedItem) for item in results))

        # Sorted descending by score
        self.assertEqual(results[0].chunk_id, "doc1:00000000-00000010:aaa")
        self.assertEqual(results[0].score, 0.91)
        self.assertEqual(results[0].original_text, "شروط ترخيص البنوك")
        self.assertEqual(
            results[0].page_ids,
            ["banking laws/cbe_law/page_1.pdf", "banking laws/cbe_law/page_2.pdf"],
        )

        # Fallback to payload["text"] and enrichment of metadata from top-level fields
        self.assertEqual(results[1].original_text, "fallback text")
        self.assertEqual(results[1].page_ids, ["Circulars/test_01/page_3.pdf"])
        self.assertEqual(results[1].metadata["title"], "Circular 1")
        self.assertEqual(results[1].metadata["language"], "en")

    def test_supports_embedding_result_objects_and_score_threshold(self) -> None:
        matches = [
            {"score": 0.85, "payload": {"chunk_id": "c1", "document_id": "d1", "original_text": "high"}},
            {"score": 0.35, "payload": {"chunk_id": "c2", "document_id": "d1", "original_text": "low"}},
        ]
        retriever = DenseRetriever(
            embedder=_ResultObjectEmbedder(),
            store=_FakeStore(matches),
            score_threshold=0.5,
        )

        items = retriever.search("capital adequacy")
        self.assertEqual([item.chunk_id for item in items], ["c1"])

        # Per-call override can relax threshold
        all_items = retriever.search("capital adequacy", score_threshold=0.2)
        self.assertEqual([item.chunk_id for item in all_items], ["c1", "c2"])

    def test_search_batch_encodes_all_queries_in_one_call(self) -> None:
        matches = [{"score": 0.8, "payload": {"chunk_id": "c1", "document_id": "d1", "original_text": "ok"}}]
        embedder = _ProtocolEmbedder()
        store = _FakeStore(matches)
        retriever = DenseRetriever(embedder=embedder, store=store)

        batched = retriever.search_batch(["first query", "second query"], limit=2)
        self.assertEqual(embedder.calls, [["first query", "second query"]])
        self.assertEqual(len(batched), 2)
        self.assertEqual(store.calls[0]["vector"], [1.0, 0.5])
        self.assertEqual(store.calls[1]["vector"], [2.0, 0.5])
        self.assertEqual(retriever.search_batch([]), [])

    def test_filters_forwarded_to_store_and_qdrant_filter_builder(self) -> None:
        store = _FakeStore([])
        retriever = DenseRetriever(embedder=_ProtocolEmbedder(), store=store)
        retriever.search("query", limit=3, filters={"language": "ar"})
        self.assertEqual(store.calls[0]["filters"], {"language": "ar"})

        class _Client:
            def query_points(self, **kwargs):
                self.kwargs = kwargs
                return type("Response", (), {"points": []})()

        qstore = QdrantChunkStore.__new__(QdrantChunkStore)
        qstore.collection = "finroute_chunks"
        qstore.client = _Client()

        qstore.search([0.1, 0.2], limit=4)
        self.assertNotIn("query_filter", qstore.client.kwargs)

        qstore.search([0.1, 0.2], limit=4, filters={"language": "ar", "document_id": ["d1", "d2"]})
        self.assertIn("query_filter", qstore.client.kwargs)
        must = qstore.client.kwargs["query_filter"].must
        self.assertEqual(len(must), 2)

    def test_validation_errors(self) -> None:
        retriever = DenseRetriever(embedder=_ProtocolEmbedder(), store=_FakeStore([]))
        with self.assertRaises(ValueError):
            retriever.search("   ")
        with self.assertRaises(ValueError):
            retriever.search("valid", limit=0)
        with self.assertRaises(ValueError):
            DenseRetriever(embedder=_ProtocolEmbedder(), store=_FakeStore([]), batch_size=0)

        class _BadEmbedder:
            def encode(self, texts: list[str]) -> list[list[float]]:
                return []

        bad = DenseRetriever(embedder=_BadEmbedder(), store=_FakeStore([]))
        with self.assertRaises(RuntimeError):
            bad.search("valid")

        class _EmptyVecEmbedder:
            def encode(self, texts: list[str]) -> list[list[float]]:
                return [[]]

        empty_vec = DenseRetriever(embedder=_EmptyVecEmbedder(), store=_FakeStore([]))
        with self.assertRaises(ValueError):
            empty_vec.search("valid")

    def test_config_loader_and_from_config(self) -> None:
        cfg = load_config(
            "configs/experiments/dense_bge_m3.yaml",
            overrides={"retrieval": {"top_k": 7, "score_threshold": 0.4}},
        )
        self.assertEqual(cfg["embedder"]["model_name"], "BAAI/bge-m3")
        self.assertEqual(cfg["qdrant"]["collection"], "finroute_chunks")
        self.assertEqual(cfg["retrieval"]["top_k"], 7)
        self.assertEqual(cfg["retrieval"]["score_threshold"], 0.4)
        self.assertEqual(config_hash(cfg), config_hash(cfg))

        retriever = DenseRetriever.from_config(cfg, embedder=_ProtocolEmbedder(), store=_FakeStore([]))
        self.assertEqual(retriever.default_limit, 7)
        self.assertEqual(retriever.score_threshold, 0.4)

    def test_search_chunks_cli_formats_and_plugins_command(self) -> None:
        fake_retriever = DenseRetriever(
            embedder=_ProtocolEmbedder(),
            store=_FakeStore(
                [
                    {
                        "score": 0.88,
                        "payload": {
                            "chunk_id": "d1:0:a",
                            "document_id": "d1",
                            "source": "Circulars/c1.json",
                            "page_numbers": [2],
                            "original_text": "المادة 5 من القانون",
                            "title": "Law",
                        },
                    }
                ]
            ),
        )
        with patch("finroute.retrieval.search_chunks.get", return_value=type("F", (), {"from_config": staticmethod(lambda cfg: fake_retriever)})):
            buf = io.StringIO()
            with redirect_stdout(buf):
                search_chunks.main(["شروط", "--limit", "3", "--json"])
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["query"], "شروط")
            self.assertEqual(payload["results"][0]["chunk_id"], "d1:0:a")
            self.assertEqual(payload["results"][0]["page_ids"], ["Circulars/c1/page_2.pdf"])

        buf_plugins = io.StringIO()
        with redirect_stdout(buf_plugins):
            rc = cli.main(["plugins"])
        self.assertEqual(rc, 0)
        registered = json.loads(buf_plugins.getvalue())
        self.assertIn("dense", registered.get("retriever", []))


if __name__ == "__main__":
    unittest.main()
