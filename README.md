# FinRoute — Multilingual Financial Document Ingestion & Retrieval

**FinRoute** is a modular, budget-aware retrieval platform for bilingual (Arabic & English) Egyptian banking and financial documents. It covers end-to-end PDF extraction to FinRoute v4.2 JSON, extraction accuracy evaluation, structure-aware & baseline chunking, API-free contextual retrieval enrichment, BGE-M3 embeddings, persistent Qdrant indexing, and semantic search.

For the full modular architecture and future experiment roadmap (BM25, Qwen3 embeddings/reranker, DuckDB tables, LightGBM & contextual-bandit routing), see [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md).

---

## Repository Structure

The active codebase lives in the installable `finroute/` package:

```text
finroute/
├── pyproject.toml                  # Installable `finroute` package + CLI entry point
├── docker-compose.yml              # Local Qdrant vector database (v1.13.4)
├── configs/
│   ├── base.yaml                   # Shared paths and ingestion settings
│   ├── contextual/                 # Chunking/contextualization configs (extracted_json.json, codex.json, prompts)
│   ├── chunkers/                   # Future chunker presets
│   ├── embedders/                  # Future embedder presets
│   └── experiments/                # Future end-to-end experiment presets
├── src/finroute/
│   ├── core/                       # Config loader, @register plugin registry, Pydantic schemas & Option 1 page_id
│   ├── ingestion/                  # Docling PDF parser, Arabic RTL table fixer, PaddleOCR-VL enricher, organizer, validator
│   ├── chunking/                   # Structure-aware, recursive, sentence, fixed-character chunkers & contextualization
│   ├── embeddings/                 # BAAI/bge-m3 embedding wrapper & demo
│   ├── stores/                     # QdrantChunkStore & chunk indexing CLI
│   ├── retrieval/                  # Semantic search CLI (BGE-M3 + Qdrant)
│   ├── evaluation/                 # Ground-truth ingestion comparison & Excel report exporter
│   ├── cli.py                      # Unified CLI (`ingest`, `eval-ingestion`, `chunk`, `index`, `search`, `plugins`)
│   └── routing/, generation/, api/ # Next-phase module placeholders
├── schemas/                        # FinRoute v4.2, chunk_input, and contextual_chunk JSON schemas
├── data/
│   ├── documents/                  # Raw PDFs (local, gitignored)
│   ├── extracted_json/             # Extracted FinRoute JSONs (PNG figure crops gitignored)
│   ├── ground_truth/               # Extraction evaluation ground-truth JSONs
│   └── benchmarks/                 # Retrieval ground-truth query benchmarks
├── contextual retrieval/           # Frozen 31-document baseline & contextualized chunks + strategy comparison reports
├── results/docling_only/           # Latest Docling ingestion evaluation reports (.xlsx, .csv, .json)
├── runs/                           # Auto-saved per-experiment retrieval outputs (gitignored)
├── docs/                           # MASTER_EXPERIMENT.md, CONTEXTUAL_RETRIEVAL.md, license
└── tests/                          # Contract tests & unit tests for chunking, contextualization, and embeddings
```

> **Note:** The top-level `document ingestion module/`, `data/`, and `contextual retrieval/` folders are preserved as legacy/reference copies from before the `finroute/` reorganization.

---

## Setup

```powershell
cd finroute
pip install -e ".[ingestion,retrieval,dev]"
```

If you run commands without installing the package, set `PYTHONPATH`:

```powershell
cd finroute
$env:PYTHONPATH = "src"
```

---

## Usage

### 1. Document Ingestion (PDF → FinRoute v4.2 JSON)
Configured via [finroute/configs/base.yaml](finroute/configs/base.yaml) (OCR disabled; optional PaddleOCR-VL figure/page enrichment; `skip_existing: true` by default):

```powershell
python -m finroute.cli ingest
```

### 2. Ingestion Evaluation (Extracted JSON vs. Ground Truth)
Compares `finroute/data/extracted_json/` against `finroute/data/ground_truth/` and writes JSON, CSV, and Excel reports to `finroute/results/docling_only/`:

```powershell
python -m finroute.evaluation.ingestion_eval --xlsx
```

Use `--results-dir results/<method_name>` to save another parser/VLM configuration separately.

### 3. Chunking & Contextual Retrieval
Defaults to `finroute/configs/contextual/extracted_json.json` (`Circulars` + `Monetary Policy Inflation` in `finroute/data/extracted_json/`) and outputs to `finroute/data/extracted_chunks/`:

```powershell
python -m finroute.cli chunk preprocess
```

Requires the BGE-M3 SentencePiece tokenizer (`sentencepiece.bpe.model`, ~5 MB) at `C:\external\bge-m3-tokenizer\sentencepiece.bpe.model` (or pass `--tokenizer <dir>`).

* To inspect the frozen 31-document contextual-retrieval experiment (`553` baseline & `553` contextualized chunks), see [MASTER_EXPERIMENT.md](finroute/docs/MASTER_EXPERIMENT.md) and [contextual retrieval/README.md](finroute/contextual%20retrieval/README.md).
* To compare `structure_aware`, `recursive`, `sentence`, and `fixed_character` chunking strategies, see [comparison_report.md](finroute/contextual%20retrieval/chunked/comparison_report.md).

### 4. Embed & Index Chunks in Qdrant
Start Qdrant (Docker Desktop required), then embed and upsert chunks with `BAAI/bge-m3`:

```powershell
docker compose up -d
python -m finroute.cli index --device cuda --recreate
```

By default, this embeds `finroute/contextual retrieval/chunked/dataset_b.contextualized.jsonl` into the `finroute_chunks` collection. Use `--original-text` to index baseline text without generated context, or `--chunks <path.jsonl>` to index a different chunk export.

### 5. Search Indexed Chunks
```powershell
python -m finroute.cli search "ما هي شروط ترخيص البنوك في مصر؟" --device cuda
```

Add `--json` for full machine-readable payloads (`document_id`, `chunk_id`, `source`, `page_numbers`, `original_text`, `score`).

If BGE-M3 is stored in a custom HuggingFace cache directory, set `HF_HOME` before indexing or searching:

```powershell
$env:HF_HOME = "D:\FinRoute\model_cache"
```

### 6. Run Tests
```powershell
python -m unittest discover -s tests -v
```
