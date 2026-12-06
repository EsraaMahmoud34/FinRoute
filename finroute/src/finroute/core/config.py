"""Configuration loader for FinRoute (YAML-backed with settings compatibility)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data if isinstance(data, dict) else {}


_CFG = _load_yaml(DEFAULT_CONFIG_PATH)
_PATHS = _CFG.get("paths", {})
_ING = _CFG.get("ingestion", {})

DATA_ROOT = PROJECT_ROOT / _PATHS.get("data_root", "data")
DOCUMENTS_DIR = PROJECT_ROOT / _PATHS.get("documents_dir", "data/documents")
OUTPUT_DIR = PROJECT_ROOT / _PATHS.get("output_dir", "data/extracted_json")
GROUND_TRUTH_DIR = PROJECT_ROOT / _PATHS.get("ground_truth_dir", "data/ground_truth")
BENCHMARKS_DIR = PROJECT_ROOT / _PATHS.get("benchmarks_dir", "data/benchmarks")
RESULTS_DIR = PROJECT_ROOT / _PATHS.get("results_dir", "results")
RUNS_DIR = PROJECT_ROOT / _PATHS.get("runs_dir", "runs")
SCHEMA_PATH = PROJECT_ROOT / _PATHS.get("schema_path", "schemas/finroute_v4_2_lite.schema (1).json")

_cats = _ING.get("categories")
CATEGORIES: tuple[str, ...] | None = tuple(_cats) if _cats else None

USE_OCR: bool = bool(_ING.get("use_ocr", False))
USE_VLM: bool = bool(_ING.get("use_vlm", True))
USE_VLM_FOR_LOW_TEXT_PAGES: bool = bool(_ING.get("use_vlm_for_low_text_pages", True))
USE_VLM_FOR_ARABIC_NUMBER_DENSE_PAGES: bool = bool(_ING.get("use_vlm_for_arabic_number_dense_pages", True))
LOW_TEXT_CHAR_THRESHOLD: int = int(_ING.get("low_text_char_threshold", 30))
ARABIC_NUMBER_DENSITY_THRESHOLD: int = int(_ING.get("arabic_number_density_threshold", 4))

SAVE_FIGURE_CROPS: bool = bool(_ING.get("save_figure_crops", True))
IMAGE_SCALE: float = float(_ING.get("image_scale", 2.0))
MAX_PAGES: int | None = _ING.get("max_pages", 200)
SKIP_EXISTING: bool = bool(_ING.get("skip_existing", True))
INCLUDE_HEADERS_FOOTERS: bool = bool(_ING.get("include_headers_footers", True))
FIX_SPLIT_NUMBERS: bool = bool(_ING.get("fix_split_numbers", True))
FIX_ARABIC_TABLES: bool = bool(_ING.get("fix_arabic_tables", True))
VLM_DEVICE: str = str(_ING.get("vlm_device", "auto"))
VLM_MAX_NEW_TOKENS: int = int(_ING.get("vlm_max_new_tokens", 1024))
