# FinRoute — Budget-Aware Retrieval for Multilingual Financial Documents

**FinRoute** is a modular, self-hosted document ingestion and retrieval platform for bilingual (Arabic & English) Egyptian banking and financial documents. The active codebase lives in the installable `finroute/` Python package and covers:

* **Document Ingestion:** OCR-free Docling PDF parsing to FinRoute v4.2 JSON, Arabic RTL table fixing, optional PaddleOCR-VL figure/page enrichment, and schema validation.
* **Ingestion Evaluation:** Ground-truth vs. extracted JSON metrics (CER/WER, numeric accuracy, reading order, table structure, figure detection) with Excel report export.
* **Chunking & Contextual Retrieval:** Structure-aware BGE-M3 token chunking (`512` tokens / `64` overlap), offline baseline strategies (`recursive`, `sentence`, `fixed_character`), and API-free Codex contextualization.
* **Embeddings, Vector Store & Search:** `BAAI/bge-m3` embeddings, persistent Qdrant storage, and bilingual semantic search with document/page metadata.

For the full directory layout and modular plugin architecture, see [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md).

---

## Setup

```powershell
cd finroute
pip install -e ".[ingestion,retrieval,dev]"
```

Or without editable install, set `PYTHONPATH` in your PowerShell session:

```powershell
cd finroute
$env:PYTHONPATH = "src"
```

---

## Usage

### 1. Document Ingestion (PDF → FinRoute v4.2 JSON)
Configured via [finroute/configs/base.yaml](finroute/configs/base.yaml) (reads `data/documents/`, writes `data/extracted_json/`, `skip_existing: true` by default):

```powershell
python -m finroute.cli ingest
```

### 2. Ingestion Evaluation (Extracted JSON vs. Ground Truth)
Compares `data/extracted_json/` against `data/ground_truth/` and saves reports to `results/docling_only/` by default:

```powershell
python -m finroute.evaluation.ingestion_eval --xlsx
```

Use `--results-dir results/<method_name>` to save another parser/VLM configuration separately.

### 3. Chunking
Defaults to `configs/contextual/extracted_json.json` (`data/extracted_json/`) and writes outputs to `data/extracted_chunks/`:

```powershell
python -m finroute.cli chunk preprocess
```

Requires the BGE-M3 SentencePiece tokenizer (`sentencepiece.bpe.model`, ~5 MB) at `C:\external\bge-m3-tokenizer\sentencepiece.bpe.model` (or pass `--tokenizer <dir>`).

### 4. Embed & Index Chunks in Qdrant
Start Qdrant (Docker Desktop required), then embed and upsert chunks with `BAAI/bge-m3`:

```powershell
docker compose up -d
python -m finroute.cli index --device cuda --recreate
```

By default, this embeds `contextual retrieval/chunked/dataset_b.contextualized.jsonl` into the `finroute_chunks` collection. Use `--original-text` for baseline text or `--chunks <path.jsonl>` for another chunk export.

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

---

## Documentation

* [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) — Modular folder structure & plugin workflow
* [finroute/docs/MASTER_EXPERIMENT.md](finroute/docs/MASTER_EXPERIMENT.md) — Frozen 31-document contextual-retrieval experiment
* [finroute/docs/CONTEXTUAL_RETRIEVAL.md](finroute/docs/CONTEXTUAL_RETRIEVAL.md) — Contextual retrieval pipeline notes
* [finroute/contextual retrieval/chunked/comparison_report.md](finroute/contextual%20retrieval/chunked/comparison_report.md) — Baseline chunking strategy comparison
