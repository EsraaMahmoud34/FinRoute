"""Contract tests for FinRoute core config, registry, schemas, and ingestion paths."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finroute.core import config
from finroute.core.registry import get, list_registered, register
from finroute.core.schemas import ChunkRecord, make_page_id


class TestFinRouteContracts(unittest.TestCase):
    def test_paths_point_inside_finroute(self) -> None:
        self.assertEqual(config.PROJECT_ROOT, ROOT)
        self.assertTrue(config.DOCUMENTS_DIR.is_dir())
        self.assertTrue(config.OUTPUT_DIR.is_dir())
        self.assertTrue(config.GROUND_TRUTH_DIR.is_dir())
        self.assertTrue(config.SCHEMA_PATH.is_file())
        self.assertTrue(config.SKIP_EXISTING)

    def test_page_id_option_1(self) -> None:
        pid = make_page_id("Circulars/test_01.json", 3)
        self.assertEqual(pid, "Circulars/test_01/page_3.pdf")
        rec = ChunkRecord(
            document_id="test_01",
            chunk_id="test_01:0:1",
            language="en",
            original_text="sample",
            metadata={"source": "Circulars\\test_01.json", "page_numbers": [1, 2]},
        )
        self.assertEqual(
            rec.page_ids,
            ["Circulars/test_01/page_1.pdf", "Circulars/test_01/page_2.pdf"],
        )

    def test_registry_roundtrip(self) -> None:
        @register("chunker", "_dummy_test_chunker")
        class DummyChunker:
            pass

        self.assertIs(get("chunker", "_dummy_test_chunker"), DummyChunker)
        self.assertIn("_dummy_test_chunker", list_registered("chunker")["chunker"])


if __name__ == "__main__":
    unittest.main()
