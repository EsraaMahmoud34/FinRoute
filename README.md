# FinRoute — Document Ingestion Module

Extracts structured FinRoute v4.2 JSON from Arabic and English financial PDFs (Docling + Arabic table RTL fixer + optional VLM figure enrichment + schema validation) and evaluates extraction accuracy against ground truth.

The chunking stage exports BGE-M3 measured baseline chunks and bilingual contexts
authored by Codex itself, without an external LLM API. See
[Current contextual-retrieval experiment and outputs](document%20ingestion%20module/MASTER_EXPERIMENT.md).
It does not implement embeddings or retrieval. Previous external-API experiments are historical artifacts.

## Project Structure

```text
document ingestion module/
├── config/settings.py           # Paths and pipeline configuration
├── schemas/                     # FinRoute v4.2 JSON schema
├── src/
│   ├── pipeline.py              # End-to-end ingestion runner
│   ├── organizer.py             # File/category routing
│   ├── docling_extractor.py     # PDF parsing & block extraction
│   ├── arabic_table_fixer.py    # Arabic RTL table HTML post-processor
│   ├── vlm_enricher.py          # VLM descriptions for charts/figures
│   └── validator.py             # JSON schema validation
├── evaluation/
│   ├── compare_folders.py       # Ground-truth vs prediction metrics
│   └── export_excel.py          # Multi-sheet Excel report generator
├── results.zip                  # Latest evaluation reports
└── requirements.txt
```

## Data Download

Large PDFs, ground truth, and extracted JSONs are hosted externally:
- **Dataset (Google Drive):** [Download Data](https://drive.google.com/file/d/11MuaKUrny0m4QwMA589AkBNz1uB13xQf/view?usp=sharing)

Download and place the `data/` folder inside `document ingestion module/`:
```text
document ingestion module/data/
├── documents/
├── ground_truth/
└── extracted_json/
```

## Setup & Usage

```bash
cd "document ingestion module"
pip install -r requirements.txt
```

**1. Run ingestion pipeline:**
```bash
python -m src.pipeline
```

**2. Run evaluation & export Excel reports:**
```bash
python -m evaluation.compare_folders --xlsx
```
