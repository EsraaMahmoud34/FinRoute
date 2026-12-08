"""Offline tests for RRF fusion, HybridRetriever, RetrievalEngine, and eval metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import finroute.retrieval  # noqa: F401
from finroute.core.registry import get
from finroute.core.schemas import RetrievalFilters, RetrievalRequest, RetrievedItem
from finroute.evaluation.retrieval_eval import (
    dedupe_page_ids,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
)
from finroute.retrieval.bm25_retriever import BM25Retriever
from finroute.retrieval.dense import DenseRetriever
from finroute.retrieval.fusion import reciprocal_rank_fusion
from finroute.retrieval.hybrid_retriever import HybridRetriever
from finroute.retrieval.service import RetrievalEngine
from finroute.stores.bm25_store import BM25ChunkStore


def _make_item(chunk_id: str, doc_id: str, score: float, source: str, pages: list[int], text: str) -> RetrievedItem:
    return RetrievedItem(
        chunk_id=chunk_id,
        document_id=doc_id,
        score=score,
        source=source,
        page_numbers=pages,
        page_ids=[f"{source.removesuffix('.json')}/page_{p}.pdf" for p in pages],
        original_text=text,
        metadata={"source": source, "page_numbers": pages},
    )


class _FakeEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[0.5, 0.5] for _ in texts]


class _FakeQdrantStore:
    def __init__(self, hits: list[dict]) -> None:
        self.hits = hits
        self.calls: list[dict] = []

    def search(self, dense_vector: list[float], *, limit: int = 5, filters: dict | None = None) -> list[dict]:
        self.calls.append({"limit": limit, "filters": filters})
        return self.hits[:limit]


class TestReciprocalRankFusion(unittest.TestCase):
    def test_rrf_scores_dedup_and_tie_breaking(self) -> None:
        a = _make_item("c1", "d1", 10.0, "Circulars/a.json", [1], "text 1")
        b_bm25 = _make_item("c2", "d2", 8.0, "Circulars/b.json", [1], "text 2")
        b_dense = _make_item("c2", "d2", 0.9, "Circulars/b.json", [1], "text 2")
        c = _make_item("c3", "d3", 0.5, "Circulars/c.json", [2], "text 3")

        fused = reciprocal_rank_fusion(
            {"bm25": [a, b_bm25, a], "dense": [b_dense, c]},
            k=60,
            weights={"bm25": 1.0, "dense": 1.0},
            limit=5,
        )
        expected_c2 = (1.0 / 62.0) + (1.0 / 61.0)
        self.assertEqual([item.chunk_id for item in fused], ["c2", "c1", "c3"])
        self.assertAlmostEqual(fused[0].score, expected_c2, places=8)
        self.assertEqual(fused[0].retrieval_method, "hybrid_rrf")
        self.assertEqual(fused[0].channel_ranks, {"bm25": 2, "dense": 1})
        self.assertAlmostEqual(fused[0].channel_scores["bm25"], 8.0)
        self.assertAlmostEqual(fused[0].channel_scores["dense"], 0.9)

    def test_weighted_rrf_respects_channel_weights(self) -> None:
        a = _make_item("c1", "d1", 5.0, "Circulars/a.json", [1], "text 1")
        b = _make_item("c2", "d2", 0.9, "Circulars/b.json", [1], "text 2")
        fused = reciprocal_rank_fusion(
            {"bm25": [a], "dense": [b]},
            k=60,
            weights={"bm25": 0.5, "dense": 2.0},
        )
        self.assertEqual(fused[0].chunk_id, "c2")


class TestHybridAndEngine(unittest.TestCase):
    def setUp(self) -> None:
        records = [
            {
                "document_id": "law194",
                "chunk_id": "law194:1",
                "language": "ar",
                "original_text": "قانون رقم ١٩٤ لسنة ٢٠٢٠ المادة الرابعة توفيق الأوضاع",
                "metadata": {"source": "banking laws/law194.json", "page_numbers": [3]},
            },
            {
                "document_id": "lic",
                "chunk_id": "lic:1",
                "language": "ar",
                "original_text": "شروط ترخيص البنوك ورأس المال المدفوع خمسة مليارات جنيه",
                "metadata": {"source": "Regulations Book/lic.json", "page_numbers": [1]},
            },
            {
                "document_id": "mpc",
                "chunk_id": "mpc:1",
                "language": "en",
                "original_text": "Monetary Policy Committee keeps overnight deposit and lending rates unchanged",
                "metadata": {"source": "Monetary Policy Committee/mpc.json", "page_numbers": [1]},
            },
        ]
        self.bm25_store = BM25ChunkStore.build_from_records(records)
        self.bm25_retriever = BM25Retriever(store=self.bm25_store)
        self.fake_embedder = _FakeEmbedder()
        self.fake_qdrant = _FakeQdrantStore(
            [
                {"score": 0.92, "payload": self.bm25_store.payloads[1]},
                {"score": 0.75, "payload": self.bm25_store.payloads[0]},
            ]
        )
        self.dense_retriever = DenseRetriever(
            embedder=self.fake_embedder,
            store=self.fake_qdrant,
        )
        self.hybrid_retriever = HybridRetriever(self.bm25_retriever, self.dense_retriever)
        self.engine = RetrievalEngine(
            bm25_retriever=self.bm25_retriever,
            dense_retriever=self.dense_retriever,
            hybrid_retriever=self.hybrid_retriever,
        )

    def test_registry_contains_dense_bm25_and_hybrid(self) -> None:
        self.assertIs(get("retriever", "bm25"), BM25Retriever)
        self.assertIs(get("retriever", "dense"), DenseRetriever)
        self.assertIs(get("retriever", "hybrid"), HybridRetriever)

    def test_bm25_strategy_never_calls_or_loads_dense(self) -> None:
        lazy_engine = RetrievalEngine(bm25_retriever=self.bm25_retriever)
        resp = lazy_engine.retrieve(
            RetrievalRequest(query="قانون 194 لسنة 2020", strategy="bm25", limit=5)
        )
        self.assertIsNone(lazy_engine._dense_retriever)
        self.assertIsNone(lazy_engine._hybrid_retriever)
        self.assertEqual(resp.strategy, "bm25")
        self.assertEqual(resp.diagnostics.query_language, "ar")
        self.assertFalse(resp.diagnostics.used_gpu)
        self.assertEqual(resp.items[0].chunk_id, "law194:1")
        self.assertIsNotNone(resp.diagnostics.bm25_top1_score)
        self.assertIsNotNone(resp.diagnostics.bm25_score_margin)

    def test_escalation_reuses_precomputed_bm25_and_reports_overlap(self) -> None:
        req = RetrievalRequest(query="قانون 194 ترخيص البنوك", strategy="bm25", limit=5)
        bm25_resp = self.engine.retrieve(req)
        hybrid_resp = self.engine.escalate_to_hybrid(req, bm25_resp)

        self.assertEqual(hybrid_resp.strategy, "hybrid")
        self.assertTrue(hybrid_resp.diagnostics.reused_precomputed_bm25)
        self.assertEqual(hybrid_resp.diagnostics.bm25_ms, 0.0)
        self.assertEqual(self.fake_embedder.calls, 1)
        self.assertEqual(hybrid_resp.diagnostics.sparse_dense_overlap_count, 2)
        self.assertAlmostEqual(hybrid_resp.diagnostics.sparse_dense_jaccard or 0.0, 1.0)

    def test_hybrid_filters_applied_to_both_channels(self) -> None:
        items = self.hybrid_retriever.search(
            "قانون 194 ترخيص البنوك",
            limit=5,
            filters=RetrievalFilters(categories=["banking laws"]),
        )
        self.assertEqual([i.chunk_id for i in items], ["law194:1"])


class TestRetrievalEvalMetrics(unittest.TestCase):
    def test_ir_metric_math(self) -> None:
        items = [
            _make_item("a1", "d1", 1.0, "Circulars/a.json", [1], "x"),
            _make_item("a2", "d1", 0.8, "Circulars/a.json", [1], "y"),
            _make_item("b1", "d2", 0.5, "Circulars/b.json", [2], "z"),
        ]
        pages = dedupe_page_ids(items)
        self.assertEqual(pages, ["Circulars/a/page_1.pdf", "Circulars/b/page_2.pdf"])
        gold = {"Circulars/b/page_2.pdf"}
        self.assertEqual(hit_at_k(pages, gold, 1), 0.0)
        self.assertEqual(hit_at_k(pages, gold, 2), 1.0)
        self.assertEqual(recall_at_k(pages, gold, 2), 1.0)
        self.assertAlmostEqual(mrr_at_k(pages, gold), 0.5)
        self.assertAlmostEqual(ndcg_at_k(pages, gold, 2), 1.0 / 1.5849625007, places=5)
        self.assertAlmostEqual(percentile([10.0, 20.0, 30.0, 40.0], 50.0), 25.0)


if __name__ == "__main__":
    unittest.main()
