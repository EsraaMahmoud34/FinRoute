"""Unit tests for cosine/dot/euclidean dense variants, path loading, evaluation metrics, profiler, tracker, and Excel export."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import finroute.retrieval  # noqa: F401
from finroute.core.registry import get
from finroute.core.schemas import RetrievedItem
from finroute.evaluation import (
    RunTracker,
    completeness_at_k,
    evaluate_query_results,
    evaluate_retrievers,
    export_comparison_excel,
    mrr,
    ndcg_at_k,
    profile_query,
    recall_at_k,
    summarize_profiles,
)
from finroute.retrieval import load_retriever_from_path
from finroute.retrieval.dense import compute_similarity


class _StaticEmbedder:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [self.mapping[t] for t in texts]


class _InMemoryVectorStore:
    """Simulates a Qdrant store whose collection distance is 'cosine', supporting scroll_vectors."""

    def __init__(self, records: list[dict], *, distance: str = "cosine") -> None:
        self.records = records
        self._distance = distance
        self.search_called = 0
        self.scroll_called = 0

    def collection_distance(self) -> str:
        return self._distance

    def scroll_vectors(self, **kwargs) -> list[dict]:
        self.scroll_called += 1
        return list(self.records)

    def search(self, dense_vector: list[float], *, limit: int = 5, filters: dict | None = None) -> list[dict]:
        self.search_called += 1
        scored = []
        for rec in self.records:
            score, raw_dist = compute_similarity(dense_vector, rec["vector"], metric=self._distance)
            scored.append(
                {
                    "score": raw_dist if (self._distance == "euclidean" and raw_dist is not None) else score,
                    "payload": rec["payload"],
                }
            )
        scored.sort(key=lambda r: r["score"], reverse=(self._distance != "euclidean"))
        return scored[:limit]


class DenseVariantTests(unittest.TestCase):
    def setUp(self) -> None:
        # Query = [1.0, 0.0]
        # doc_aligned_large: cosine=1.0, dot=10.0, euclidean_dist=9.0 -> euc_sim=0.10
        # doc_close:         cosine=0.8/sqrt(0.64+0.36)=0.8, dot=0.8, euclidean_dist=sqrt(0.04+0.36)=0.632 -> euc_sim=0.613
        # doc_unit_aligned:  cosine=1.0, dot=1.0,  euclidean_dist=0.0 -> euc_sim=1.0
        self.records = [
            {
                "vector": [10.0, 0.0],
                "payload": {
                    "chunk_id": "c_large",
                    "document_id": "d1",
                    "source": "Circulars/d1.json",
                    "page_numbers": [1],
                    "original_text": "Large norm aligned",
                },
            },
            {
                "vector": [0.8, 0.6],
                "payload": {
                    "chunk_id": "c_close",
                    "document_id": "d2",
                    "source": "Circulars/d2.json",
                    "page_numbers": [2],
                    "original_text": "Unit angled",
                },
            },
            {
                "vector": [0.5, 0.0],
                "payload": {
                    "chunk_id": "c_half",
                    "document_id": "d3",
                    "source": "Circulars/d3.json",
                    "page_numbers": [3],
                    "original_text": "Half unit aligned",
                },
            },
        ]
        self.embedder = _StaticEmbedder({"q": [1.0, 0.0]})

    def test_variants_registered_and_loadable_by_file_path(self) -> None:
        for name, rel_path, expected_metric in [
            ("dense_cosine", "src/finroute/retrieval/cosine/dense.py", "cosine"),
            ("dense_dot", "src/finroute/retrieval/dot/dense.py", "dot"),
            ("dense_euclidean", "src/finroute/retrieval/euclidean/dense.py", "euclidean"),
        ]:
            reg_cls = get("retriever", name)
            self.assertEqual(reg_cls.metric, expected_metric)

            loaded = load_retriever_from_path(
                rel_path,
                embedder=self.embedder,
                store=_InMemoryVectorStore(self.records),
            )
            self.assertEqual(loaded.metric, expected_metric)
            self.assertIsInstance(loaded, reg_cls)

    def test_cosine_dot_and_euclidean_scores_and_rankings_differ(self) -> None:
        store = _InMemoryVectorStore(self.records, distance="cosine")
        r_cos = load_retriever_from_path("src/finroute/retrieval/cosine/dense.py", embedder=self.embedder, store=store)
        r_dot = load_retriever_from_path("src/finroute/retrieval/dot/dense.py", embedder=self.embedder, store=store)
        r_euc = load_retriever_from_path("src/finroute/retrieval/euclidean/dense.py", embedder=self.embedder, store=store)

        cos_items = r_cos.search("q", limit=3)
        dot_items = r_dot.search("q", limit=3)
        euc_items = r_euc.search("q", limit=3)

        # Cosine uses native store search because store distance == 'cosine'
        self.assertEqual(store.search_called, 1)
        # Dot and Euclidean automatically used exact scroll_vectors because store distance != their metric
        self.assertEqual(store.scroll_called, 2)

        # Dot ranks c_large first with score 10.0
        self.assertEqual([i.chunk_id for i in dot_items], ["c_large", "c_close", "c_half"])
        self.assertAlmostEqual(dot_items[0].score, 10.0, places=5)

        # Euclidean ranks c_half (dist=0.5, sim=1/1.5=0.6667) > c_close (dist=sqrt(0.4)~0.632, sim=0.6126) > c_large (dist=9.0, sim=0.1)
        self.assertEqual([i.chunk_id for i in euc_items], ["c_half", "c_close", "c_large"])
        self.assertAlmostEqual(euc_items[0].score, 1.0 / 1.5, places=5)
        self.assertAlmostEqual(euc_items[0].metadata["raw_distance"], 0.5, places=5)
        self.assertAlmostEqual(euc_items[1].metadata["raw_distance"], math.sqrt(0.4), places=5)

        # Cosine ranks aligned vectors (1.0) above angled (0.8)
        self.assertAlmostEqual(cos_items[0].score, 1.0, places=5)
        self.assertAlmostEqual(cos_items[2].score, 0.8, places=5)


class EvaluationAndExcelTests(unittest.TestCase):
    def test_metrics_recall_mrr_ndcg_completeness(self) -> None:
        retrieved = ["p2", "p1", "p2", "p3", "p4"]
        relevant = {"p1", "p3"}

        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 1), 0.0)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 3), 1.0)

        self.assertAlmostEqual(completeness_at_k(retrieved, relevant, 2), 0.0)
        self.assertAlmostEqual(completeness_at_k(retrieved, relevant, 3), 1.0)

        self.assertAlmostEqual(mrr(retrieved, relevant), 0.5)  # p1 is rank 2 after dedup

        # Deduplicated retrieved = ["p2", "p1", "p3", "p4"]
        # Gains at ranks 1..3 = [0, 1, 1] -> DCG = 1/log2(3) + 1/log2(4)
        # Ideal gains = [1, 1] -> IDCG = 1/log2(2) + 1/log2(3)
        expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(4))
        expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k(retrieved, relevant, 3), expected_dcg / expected_idcg, places=6)

        items = [
            RetrievedItem(chunk_id="c1", document_id="d1", score=0.9, source="s", page_numbers=[1], page_ids=["p1"]),
            RetrievedItem(chunk_id="c2", document_id="d1", score=0.6, source="s", page_numbers=[3], page_ids=["p3"]),
        ]
        ev = evaluate_query_results(items, ["p1", "p3"], ks=(1, 5))
        self.assertEqual(ev["mrr"], 1.0)
        self.assertEqual(ev["recall@1"], 0.5)
        self.assertEqual(ev["completeness@1"], 0.0)
        self.assertEqual(ev["recall@5"], 1.0)
        self.assertEqual(ev["completeness@5"], 1.0)
        self.assertAlmostEqual(ev["top1_score"], 0.9)
        self.assertAlmostEqual(ev["mean_score"], 0.75)

    def test_profiler_tracker_comparison_and_excel_export(self) -> None:
        with profile_query() as prof:
            _ = sum(range(1000))
        self.assertGreaterEqual(prof.latency_ms, 0.0)
        summary_prof = summarize_profiles([prof])
        self.assertIn("p50_latency_ms", summary_prof)
        self.assertIn("p95_latency_ms", summary_prof)

        records = [
            {
                "vector": [10.0, 0.0],
                "payload": {
                    "chunk_id": "c1",
                    "document_id": "d1",
                    "source": "Circulars/doc1.json",
                    "page_numbers": [1],
                    "original_text": "Relevant chunk",
                },
            },
            {
                "vector": [0.5, 0.0],
                "payload": {
                    "chunk_id": "c2",
                    "document_id": "d2",
                    "source": "Circulars/doc2.json",
                    "page_numbers": [2],
                    "original_text": "Second chunk",
                },
            },
        ]
        embedder = _StaticEmbedder({"q1": [1.0, 0.0]})
        store = _InMemoryVectorStore(records, distance="cosine")
        retrievers = {
            "cosine": load_retriever_from_path("src/finroute/retrieval/cosine/dense.py", embedder=embedder, store=store),
            "dot": load_retriever_from_path("src/finroute/retrieval/dot/dense.py", embedder=embedder, store=store),
            "euclidean": load_retriever_from_path("src/finroute/retrieval/euclidean/dense.py", embedder=embedder, store=store),
        }
        queries = [
            {
                "query_id": "q_001",
                "query": "q1",
                "relevant_page_ids": ["Circulars/doc1/page_1.pdf"],
                "relevant_chunk_ids": [],
                "relevant_document_ids": [],
            }
        ]
        results = evaluate_retrievers(retrievers, queries, ks=(1, 5), top_k=2)
        self.assertEqual(len(results["summary"]), 3)
        self.assertEqual(len(results["score_comparison"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            tracker = RunTracker("unit_dense_cmp", runs_dir=tmp)
            tracker.save_config({"test": True})
            tracker.save_metrics({"methods": results["summary"]})
            tracker.save_per_query(results["per_query_traces"])
            xlsx_path = export_comparison_excel(
                results,
                tracker.run_dir / "summary.xlsx",
                metadata_rows=[{"key": "mode", "value": "unit_test"}],
            )
            self.assertTrue((tracker.run_dir / "config_resolved.yaml").is_file())
            self.assertTrue((tracker.run_dir / "metrics.json").is_file())
            self.assertTrue((tracker.run_dir / "per_query.jsonl").is_file())
            self.assertTrue(xlsx_path.is_file())

            wb = load_workbook(xlsx_path)
            self.assertEqual(wb.sheetnames, ["Summary", "Score Comparison", "Per-Query Results", "Run Metadata"])
            summary_ws = wb["Summary"]
            methods = [summary_ws.cell(row=r, column=1).value for r in range(2, summary_ws.max_row + 1)]
            self.assertEqual(methods, ["cosine", "dot", "euclidean"])

            metrics_loaded = json.loads((tracker.run_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(len(metrics_loaded["methods"]), 3)


if __name__ == "__main__":
    unittest.main()
