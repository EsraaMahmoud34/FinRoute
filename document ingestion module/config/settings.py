"""Paths and extraction options for the document ingestion project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_ROOT / "documents"
OUTPUT_DIR = DATA_ROOT / "extracted_json"
SCHEMA_PATH = PROJECT_ROOT / "schemas" / "finroute_v4_2_lite.schema (1).json"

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

