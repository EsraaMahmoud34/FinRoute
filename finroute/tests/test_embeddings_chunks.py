"""Contract tests for the chunk-to-embedding handoff (no model download needed)."""
from __future__ import annotations

import unittest
from pathlib import Path

from finroute.core.registry import get
from finroute.core.schemas import BaseEmbedder, ChunkRecord, RetrievedItem
from finroute.embeddings import BGEM3Embedder
from finroute.embeddings.embeddings import Embedder, EmbeddingResult
from finroute.stores.vector_store import chunk_payload, point_id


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

        from finroute.stores.vector_store import QdrantChunkStore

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

        from finroute.stores.vector_store import QdrantChunkStore

        store = QdrantChunkStore.__new__(QdrantChunkStore)
        store.collection = "finroute_chunks"
        store.client = Client()
        items = store.search_items([0.1, 0.2], limit=2)

        self.assertEqual(len(items), 1)
        self.assertIsInstance(items[0], RetrievedItem)
        self.assertEqual(items[0].page_ids, ["Circulars/test_01/page_3.pdf"])
        self.assertEqual(items[0].original_text, "النص الأصلي")

    def test_stores_reexports_the_embeddings_vector_store(self):
        from finroute.embeddings import vector_store as embeddings_store
        from finroute.stores import vector_store as stores_store

        self.assertIs(stores_store.QdrantChunkStore, embeddings_store.QdrantChunkStore)
        self.assertIs(stores_store.chunk_payload, embeddings_store.chunk_payload)
        self.assertIs(stores_store.point_id, embeddings_store.point_id)
        self.assertIs(stores_store.to_retrieved_item, embeddings_store.to_retrieved_item)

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

    def test_indexer_rejects_duplicate_chunk_ids_before_embedding(self):
        import tempfile

        from finroute.embeddings.index_chunks import load_records

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chunks.jsonl"
            row = '{"chunk_id": "same", "document_id": "document"}\n'
            path.write_text(row + row, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate chunk_id"):
                load_records(path)

    def test_embedder_prefers_local_weight_snapshot(self):
        import tempfile

        from finroute.embeddings.embeddings import local_model_snapshot

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "models--BAAI--bge-m3" / "snapshots" / "abc"
            snapshot.mkdir(parents=True)
            (snapshot / "pytorch_model.bin").write_bytes(b"weights")
            found = local_model_snapshot("BAAI/bge-m3", cache_roots=[root])

        self.assertEqual(found, snapshot)

    def test_tokenizer_falls_back_to_cached_bge_m3(self):
        import tempfile
        from unittest.mock import patch

        from finroute.embeddings import index_chunks

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "models--BAAI--bge-m3" / "snapshots" / "abc" / "sentencepiece.bpe.model"
            model.parent.mkdir(parents=True)
            model.write_bytes(b"model")
            with patch.object(index_chunks, "chunking_config", return_value={}):
                found = index_chunks.resolve_tokenizer_path(None, cache_roots=[root])

        self.assertEqual(found, model)

    def test_index_uses_structure_aware_chunking(self):
        import json
        import tempfile

        from finroute.chunking import master
        from finroute.embeddings.index_chunks import build_records

        document = {
            "document": {"doc_id": "law", "title": "Law", "language": "ar"},
            "pages": [
                {"page_no": 1, "blocks": [{"type": "text", "text": "المادة ١\nيلتزم البنك بحفظ السجلات الأصلية."}]},
                {"page_no": 2, "blocks": [{"type": "text", "text": "المادة ٢\nتحدد هذه المادة شروط الترخيص."}]},
            ],
        }

        class Tokens:
            name = "wordpunct-v1"

            def encode(self, text, **kwargs):
                import re

                return re.findall(r"\w+|[^\w\s]", text)

        previous = master.ENC
        try:
            with tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                target = folder / "laws" / "example.json"
                target.parent.mkdir()
                target.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
                records = build_records(
                    folder,
                    chunker="structure_aware",
                    size=512,
                    overlap=64,
                    tokenizer=Tokens(),
                )
        finally:
            master.ENC = previous
            master.count.cache_clear()

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["metadata"]["chunking"]["method"], "structure_aware_recursive")
        self.assertEqual(records[0]["metadata"]["page_numbers"], [1])
        self.assertEqual(records[1]["metadata"]["page_numbers"], [2])
        embedded = FakeEmbedder().embed_chunk_records(records)
        self.assertEqual(embedded[0].chunk_id, records[0]["chunk_id"])
        self.assertEqual(embedded[0].original_text, records[0]["original_text"])

    def test_index_uses_character_chunking(self):
        import json
        import tempfile

        from finroute.embeddings.index_chunks import build_records

        document = {
            "document": {"doc_id": "note", "title": "Note"},
            "pages": [{"page_no": 1, "blocks": [{"type": "text", "text": "abcdefghijklmnopqrstuvwxyz"}]}],
        }
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / "note.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            records = build_records(folder, chunker="characters", size=10, overlap=2)

        self.assertGreater(len(records), 1)
        self.assertEqual(records[0]["metadata"]["chunking"]["algorithm"], "characters-v1")
        self.assertTrue(records[0]["original_text"])
        self.assertEqual(records[0]["document_id"], "note")


if __name__ == "__main__":
    unittest.main()
