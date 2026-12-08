"""Contract tests for the chunk-to-embedding handoff (no model download needed)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finroute.core.registry import get
from finroute.core.schemas import BaseEmbedder, ChunkRecord, RetrievedItem
from finroute.embeddings import BGEM3Embedder, Embedder, EmbeddingResult, chunk_payload, point_id


class FakeEmbedder(Embedder):
    def __init__(self):
        # These contract tests exercise the handoff without loading BGE-M3.
        pass

    def encode(self, texts):
        return [EmbeddingResult(text=text, dense=[float(index), 1.0]) for index, text in enumerate(texts)]


def record(chunk_id="document:00000000-00000010:abc"):
    return {
        "document_id": "document",
        "chunk_id": chunk_id,
        "language": "ar",
        "original_text": "النص الأصلي",
        "contextualized_text": "سياق موجز\n\nالنص الأصلي",
        "metadata": {
            "source": "banking laws/example.json",
            "document": {"title": "Example"},
            "page_numbers": [1],
            "char_start": 0,
            "char_end": 10,
        },
    }


class ChunkEmbeddingTests(unittest.TestCase):
    def test_contextualized_text_is_embedded_but_source_text_is_retained(self):
        embedding = FakeEmbedder().embed_chunk_records([record()])[0]

        self.assertEqual(embedding.chunk_id, "document:00000000-00000010:abc")
        self.assertEqual(embedding.text, "سياق موجز\n\nالنص الأصلي")
        self.assertEqual(embedding.original_text, "النص الأصلي")
        self.assertEqual(embedding.metadata["source"], "banking laws/example.json")

    def test_baseline_record_falls_back_to_original_text(self):
        baseline = record()
        del baseline["contextualized_text"]

        embedding = FakeEmbedder().embed_chunk_records([baseline])[0]

        self.assertEqual(embedding.text, "النص الأصلي")

    def test_duplicate_chunk_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate chunk_id"):
            FakeEmbedder().embed_chunk_records([record(), record()])

    def test_vector_payload_has_stable_identity_and_retrieval_fields(self):
        embedding = FakeEmbedder().embed_chunk_records([record()])[0]
        payload = chunk_payload(embedding)

        self.assertEqual(payload["chunk_id"], embedding.chunk_id)
        self.assertEqual(payload["original_text"], embedding.original_text)
        self.assertEqual(payload["source"], "banking laws/example.json")
        self.assertEqual(point_id(embedding.chunk_id), point_id(embedding.chunk_id))
        self.assertNotEqual(point_id(embedding.chunk_id), point_id("another-chunk"))

    def test_search_returns_score_and_payload_without_vectors(self):
        class Point:
            score = 0.91
            payload = {"chunk_id": "document:chunk", "original_text": "النص الأصلي"}

        class Client:
            def query_points(self, **kwargs):
                self.kwargs = kwargs
                return type("Response", (), {"points": [Point()]})()

        from finroute.embeddings.vector_store import QdrantChunkStore

        store = QdrantChunkStore.__new__(QdrantChunkStore)
        store.collection = "finroute_chunks"
        store.client = Client()
        results = store.search([0.1, 0.2], limit=3)

        self.assertEqual(results, [{"score": 0.91, "payload": Point.payload}])
        self.assertEqual(store.client.kwargs["limit"], 3)
        self.assertFalse(store.client.kwargs["with_vectors"])

    def test_chunk_record_model_is_accepted_and_payload_includes_page_ids(self):
        chunk_model = ChunkRecord(**record())
        embedding = FakeEmbedder().embed_chunk_records([chunk_model])[0]
        payload = chunk_payload(embedding)

        self.assertEqual(embedding.chunk_id, chunk_model.chunk_id)
        self.assertEqual(payload["page_ids"], ["banking laws/example/page_1.pdf"])

    def test_bge_m3_registered_and_satisfies_base_embedder(self):
        self.assertIs(get("embedder", "bge_m3"), BGEM3Embedder)
        adapter = BGEM3Embedder.__new__(BGEM3Embedder)
        adapter.embedder = FakeEmbedder()
        self.assertIsInstance(adapter, BaseEmbedder)
        self.assertEqual(adapter.encode(["hello", "world"]), [[0.0, 1.0], [1.0, 1.0]])

    def test_search_items_returns_canonical_retrieved_items(self):
        class Point:
            score = 0.88
            payload = {
                "chunk_id": "document:chunk",
                "document_id": "document",
                "source": "Circulars/test_01.json",
                "page_numbers": [3],
                "original_text": "النص الأصلي",
                "metadata": {"source": "Circulars/test_01.json", "page_numbers": [3]},
            }

        class Client:
            def query_points(self, **kwargs):
                return type("Response", (), {"points": [Point()]})()

        from finroute.embeddings.vector_store import QdrantChunkStore

        store = QdrantChunkStore.__new__(QdrantChunkStore)
        store.collection = "finroute_chunks"
        store.client = Client()
        items = store.search_items([0.1, 0.2], limit=2)

        self.assertEqual(len(items), 1)
        self.assertIsInstance(items[0], RetrievedItem)
        self.assertEqual(items[0].page_ids, ["Circulars/test_01/page_3.pdf"])
        self.assertEqual(items[0].original_text, "النص الأصلي")

    def test_cpu_device_disables_fp16(self):
        from finroute.embeddings import embeddings as emb_mod

        captured: dict = {}

        class DummyFlagModel:
            def __init__(self, model_name, use_fp16=True, device=None):
                captured["use_fp16"] = use_fp16
                captured["device"] = device

        original = emb_mod.BGEM3FlagModel
        emb_mod.BGEM3FlagModel = DummyFlagModel
        try:
            Embedder(use_fp16=True, device="cpu")
        finally:
            emb_mod.BGEM3FlagModel = original

        self.assertEqual(captured, {"use_fp16": False, "device": "cpu"})


if __name__ == "__main__":
    unittest.main()
