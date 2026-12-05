"""Dense retrieval maps a query embedding onto ranked chunk hits."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from retrieval_methods.dense_retrieval import DenseRetriever


class _QueryEmbedding:
    def __init__(self, dense: list[float]):
        self.dense = dense


class FakeEmbedder:
    def __init__(self):
        self.queries: list[str] = []

    def encode_single(self, text: str) -> _QueryEmbedding:
        self.queries.append(text)
        return _QueryEmbedding([0.2, 0.8])


class FakeStore:
    def __init__(self, matches: list[dict]):
        self.matches = matches
        self.calls: list[tuple[list[float], int]] = []

    def search(self, dense_vector, *, limit=5):
        self.calls.append((list(dense_vector), limit))
        return self.matches[:limit]


def match(chunk_id="law:0001", score=0.91):
    return {
        "score": score,
        "payload": {
            "chunk_id": chunk_id,
            "document_id": "law",
            "original_text": "النص الأصلي",
            "source": "banking laws/example.json",
            "title": "Example",
            "page_numbers": [3, 4],
        },
    }


class DenseRetrievalTests(unittest.TestCase):
    def test_retrieve_embeds_the_query_and_returns_ranked_hits(self):
        embedder = FakeEmbedder()
        store = FakeStore([match(), match("law:0002", score=0.4)])
        hits = DenseRetriever(embedder, store).retrieve("  شروط الترخيص  ", limit=2)

        self.assertEqual(embedder.queries, ["شروط الترخيص"])
        self.assertEqual(store.calls, [([0.2, 0.8], 2)])
        self.assertEqual([hit.rank for hit in hits], [1, 2])
        self.assertEqual(hits[0].chunk_id, "law:0001")
        self.assertEqual(hits[0].score, 0.91)
        self.assertEqual(hits[0].original_text, "النص الأصلي")
        self.assertEqual(hits[0].source, "banking laws/example.json")
        self.assertEqual(hits[0].title, "Example")
        self.assertEqual(hits[0].page_numbers, [3, 4])
        self.assertEqual(hits[0].to_dict()["document_id"], "law")

    def test_empty_query_is_rejected_before_search(self):
        embedder = FakeEmbedder()
        store = FakeStore([match()])
        with self.assertRaisesRegex(ValueError, "query must not be empty"):
            DenseRetriever(embedder, store).retrieve("   ")
        self.assertEqual(embedder.queries, [])
        self.assertEqual(store.calls, [])

    def test_limit_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "limit must be positive"):
            DenseRetriever(FakeEmbedder(), FakeStore([])).retrieve("ترخيص", limit=0)

    def test_hit_requires_chunk_identity_and_source_text(self):
        broken = match()
        del broken["payload"]["original_text"]
        with self.assertRaisesRegex(ValueError, "missing original_text"):
            DenseRetriever(FakeEmbedder(), FakeStore([broken])).retrieve("ترخيص")


if __name__ == "__main__":
    unittest.main()
