"""Shared paths, YAML/JSON loading, overrides and stable config fingerprints."""

import hashlib
import json
import os
from pathlib import Path


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """Load a mapping and merge explicit overrides; paths remain caller-owned."""
    import yaml

    value = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Configuration must be a mapping")
    result = dict(value)
    for key, item in (overrides or {}).items():
        if isinstance(result.get(key), dict) and isinstance(item, dict):
            result[key] = {**result[key], **item}
        else:
            result[key] = item
    return result


def config_hash(config: dict) -> str:
    encoded = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


PROJECT_ROOT = Path(os.environ.get("FINROUTE_ROOT", next(
    (p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file()),
    Path.cwd(),
))).resolve()
CONFIGS_DIR = PROJECT_ROOT / "configs"
_base_path = CONFIGS_DIR / "base.yaml"
_base = load_config(_base_path) if _base_path.is_file() else {}
_paths = _base.get("paths", {})
DATA_ROOT = PROJECT_ROOT / _paths.get("data", "data")
DOCUMENTS_DIR = PROJECT_ROOT / _paths.get("documents", "data/docs")
OUTPUT_DIR = PROJECT_ROOT / _paths.get("canonical", "data/jsons")
RUNS_DIR = PROJECT_ROOT / _paths.get("runs", "runs")
RESULTS_DIR = PROJECT_ROOT / _paths.get("results", "results")
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "ingestion/schemas/finroute_v4_2_lite.schema (1).json"
QDRANT_URL = _base.get("qdrant", {}).get("url", "http://localhost:6333")
QDRANT_COLLECTION = _base.get("qdrant", {}).get("collection", "finroute_chunks")

# Set to a tuple of folder names to limit a run. None processes every category
# directory currently present in data/documents.
CATEGORIES: tuple[str, ...] | None = None

USE_OCR = False  # OCR is intentionally disabled in this project.
USE_VLM = True
USE_VLM_FOR_LOW_TEXT_PAGES = True
USE_VLM_FOR_ARABIC_NUMBER_DENSE_PAGES = True
LOW_TEXT_CHAR_THRESHOLD = 30
ARABIC_NUMBER_DENSITY_THRESHOLD = 4

SAVE_FIGURE_CROPS = True
IMAGE_SCALE = 2.0
MAX_PAGES: int | None = 200
SKIP_EXISTING = False
INCLUDE_HEADERS_FOOTERS = True
FIX_SPLIT_NUMBERS = True
FIX_ARABIC_TABLES = True
VLM_DEVICE = "auto"  # auto, cpu, or gpu
VLM_MAX_NEW_TOKENS = 1024

