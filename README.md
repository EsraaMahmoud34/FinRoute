# FinRoute — Document Ingestion Module

Extracts structured FinRoute v4.2 JSON from Arabic and English financial PDFs (Docling + Arabic table RTL fixer + optional VLM figure enrichment + schema validation) and evaluates extraction accuracy against ground truth.

The chunking stage exports BGE-M3 measured baseline chunks and bilingual contexts
authored by Codex itself, without an external LLM API. See
[Current contextual-retrieval experiment and outputs](document%20ingestion%20module/MASTER_EXPERIMENT.md).
The embedding/indexing handoff is now implemented separately with BGE-M3 and a
persistent Qdrant collection.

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

## Embed and index the chunks

Start the local vector database (Docker Desktop must be running):

```bash
cd "document ingestion module"
docker compose -f docker-compose.vector-db.yml up -d
python -m src.index_chunks --recreate
```

The default command embeds `data/final_contextual_retrieval/dataset_b.contextualized.jsonl`,
upserts its frozen chunk IDs into Qdrant's `finroute_chunks` collection, and
verifies that the saved point count matches the input. Use `--original-text` to
index the baseline text without generated context, or `--chunks` to index a
different JSONL chunk export.

## Search the indexed chunks

With Qdrant running, query the same BGE-M3 model against the stored vectors:

```bash
python -m src.search_chunks "ما هي شروط ترخيص البنوك في مصر؟" --device cuda
```

The command prints the highest-scoring original chunks together with their
source document and page metadata. Add `--json` for complete machine-readable
payloads.

If BGE-M3 was downloaded into the project cache, set the same cache location in
each new PowerShell session before indexing or searching:

```powershell
$env:HF_HOME = "D:\FinRoute\model_cache"
```
