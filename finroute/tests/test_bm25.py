"""Offline unit tests for bilingual text processing and persistent BM25 retrieval."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finroute.core.registry import get
from finroute.core.schemas import RetrievalFilters
from finroute.retrieval.bm25_retriever import BM25Retriever
from finroute.retrieval.text_processing import (
    detect_query_language,
    normalize_text,
    strip_html_tags,
    tokenize_bilingual,
    unwrap_figure_json,
)
from finroute.stores.bm25_store import BM25ChunkStore


def _sample_records() -> list[dict]:
    return [
        {
            "document_id": "law194",
            "chunk_id": "law194:0001:aaa",
            "language": "ar",
            "original_text": "( المادة الرابعة )\nيلتزم المخاطبون بتوفيق أوضاعهم خلال سنة بموجب قانون رقم ١٩٤ لسنة ٢٠٢٠.",
            "contextualized_text": "المادة الرابعة من قانون البنك المركزي رقم ١٩٤ لسنة ٢٠٢٠.\n\n( المادة الرابعة )\nيلتزم المخاطبون بتوفيق أوضاعهم خلال سنة بموجب قانون رقم ١٩٤ لسنة ٢٠٢٠.",
            "metadata": {
                "source": "banking laws/CBE Law No. 194 of 2020.json",
                "document": {"title": "قانون رقم ١٩٤ لسنة ٢٠٢٠"},
                "page_numbers": [3],
            },
        },
        {
            "document_id": "mpc_en",
            "chunk_id": "mpc_en:0001:bbb",
            "language": "en",
            "original_text": "MPC decides to raise key policy rates by 100 bps to achieve the 7% inflation target.",
            "contextualized_text": "Press release from October 29, 2026.\n\nMPC decides to raise key policy rates by 100 bps to achieve the 7% inflation target.",
            "metadata": {
                "source": "Monetary Policy Committee/MPC_Oct_2026.json",
                "document": {"title": "MPC Press Release"},
                "page_numbers": [1],
            },
        },
        {
            "document_id": "table_ar",
            "chunk_id": "table_ar:0001:ccc",
            "language": "ar",
            "original_text": '{"description": "شعار البنك", "kind": "image", "visible_text": ["دعم مصر"]}\n<table dir="rtl"><tr><td>حساب ٣٠٦</td><td>بنك مصر</td></tr></table>',
            "metadata": {
                "source": "Circulars/Account_306.json",
                "document": {"title": "حساب دعم مصر"},
                "page_numbers": [1, 2],
            },
        },
    ]


class TestTextProcessing(unittest.TestCase):
    def test_arabic_normalization_digits_diacritics_and_letters(self) -> None:
        raw = "قَانُونُ رَقْمِ ١٩٤ لِسَنَةِ ٢٠٢٠ — أَحْكَامُ الإِدَارَةِ والمُحَافَظَة على الحــــساب"
        tokens = tokenize_bilingual(raw)
        self.assertIn("194", tokens)
        self.assertIn("2020", tokens)
        self.assertIn("احكام", tokens)
        self.assertIn("الاداره", tokens)
        self.assertIn("والمحافظه", tokens)
        self.assertIn("الحساب", tokens)

    def test_html_and_figure_json_unwrapping(self) -> None:
        raw = '{"description": "شعار البنك", "kind": "image", "visible_text": ["دعم مصر"]}\n<table><tr><td>العدد ٣٧</td><td>٢٠٢٠</td></tr></table>'
        unwrapped = unwrap_figure_json(raw)
        self.assertNotIn('"description"', unwrapped)
        self.assertIn("شعار البنك", unwrapped)
        self.assertIn("دعم مصر", unwrapped)
        stripped = strip_html_tags(unwrapped)
        self.assertNotIn("<td>", stripped)
        norm = normalize_text(raw)
        self.assertIn("37", norm)
        self.assertIn("2020", norm)

    def test_detect_query_language(self) -> None:
        self.assertEqual(detect_query_language("ما هي شروط ترخيص البنوك؟"), "ar")
        self.assertEqual(detect_query_language("What is the inflation target?"), "en")
        self.assertEqual(detect_query_language("قانون CBE Law 194"), "mixed")


class TestBM25StoreAndRetriever(unittest.TestCase):
    def test_build_search_and_persistence_roundtrip(self) -> None:
        records = _sample_records()
        store = BM25ChunkStore.build_from_records(records)
        self.assertEqual(store.count(), 3)

        hits = store.search("قانون 194 لسنة 2020 المادة الرابعة", limit=2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0]["payload"]["chunk_id"], "law194:0001:aaa")

        table_hits = store.search("حساب 306 دعم مصر", limit=2)
        self.assertGreaterEqual(len(table_hits), 1)
        self.assertEqual(table_hits[0]["payload"]["chunk_id"], "table_ar:0001:ccc")

        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp) / "bm25_test"
            manifest = store.save(idx_dir)
            self.assertEqual(manifest["chunk_count"], 3)
            self.assertGreater(store.disk_size_bytes(), 0)

            reloaded = BM25ChunkStore.load(idx_dir)
            self.assertEqual(reloaded.count(), 3)
            reloaded_hits = reloaded.search("100 bps inflation target", limit=2)
            self.assertEqual(reloaded_hits[0]["payload"]["chunk_id"], "mpc_en:0001:bbb")

    def test_pre_retrieval_filters_and_zero_hits(self) -> None:
        store = BM25ChunkStore.build_from_records(_sample_records())
        en_only = store.search("100 bps", limit=5, filters=RetrievalFilters(languages=["ar"]))
        self.assertEqual(en_only, [])

        cat_hits = store.search(
            "حساب 306",
            limit=5,
            filters=RetrievalFilters(categories=["circulars"]),
        )
        self.assertEqual(len(cat_hits), 1)
        self.assertEqual(cat_hits[0]["payload"]["chunk_id"], "table_ar:0001:ccc")

        no_match = store.search("zzzznonexistenttoken12345", limit=5)
        self.assertEqual(no_match, [])

    def test_duplicate_chunk_id_rejected(self) -> None:
        records = _sample_records()
        dup = dict(records[0])
        with self.assertRaisesRegex(ValueError, "duplicate chunk_id"):
            BM25ChunkStore.build_from_records([records[0], dup])

    def test_bm25_retriever_and_registry(self) -> None:
        store = BM25ChunkStore.build_from_records(_sample_records())
        retriever = BM25Retriever(store=store)
        items = retriever.search("raise key policy rates 100 bps", limit=2)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].chunk_id, "mpc_en:0001:bbb")
        self.assertEqual(items[0].retrieval_method, "bm25")
        self.assertEqual(items[0].channel_ranks, {"bm25": 1})
        self.assertEqual(
            items[0].page_ids,
            ["Monetary Policy Committee/MPC_Oct_2026/page_1.pdf"],
        )
        self.assertIs(get("retriever", "bm25"), BM25Retriever)

    def test_jsonl_loading(self) -> None:
        records = _sample_records()
        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "chunks.jsonl"
            jsonl_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )
            store = BM25ChunkStore.build_from_jsonl(jsonl_path, text_field="original_text")
            self.assertEqual(store.count(), 3)


if __name__ == "__main__":
    unittest.main()
