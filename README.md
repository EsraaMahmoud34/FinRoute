# FinRoute — Document Ingestion Module

Extracts structured FinRoute v4.2 JSON from Arabic and English financial PDFs (Docling + Arabic table RTL fixer + optional VLM figure enrichment + schema validation) and evaluates extraction accuracy against ground truth.

The chunking stage exports BGE-M3 measured baseline chunks and bilingual contexts
authored by Codex itself, without an external LLM API. See
[Current contextual-retrieval experiment and outputs](chunking/MASTER_EXPERIMENT.md).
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

chunking/
├── config/                      # Codex & legacy contextual configs/prompts
├── schemas/                     # Chunk input & contextual chunk schemas
├── tests/                       # Chunking & contextualization unit tests
├── chunking.py                  # Shared document loader & baseline chunker
├── master.py                    # Structure-aware BGE-M3 chunker & scope builder
├── chunking_strategies.py       # Strategy comparison (recursive, sentence, fixed)
├── codex_contexts.py            # Codex batch preparation & assembly
├── codex_validation.py          # Baseline span & token validation
├── export_chunk_files.py        # Export JSONL chunks to per-document JSONs
├── contextualize.py             # Legacy external-API contextualizer (retired)
├── context_checkpoint.py        # SQLite checkpoint & process lock
└── context_providers.py         # Legacy Anthropic/Gemini HTTP adapters

embedding/
├── tests/                       # Chunk-to-embedding & Qdrant contract tests
├── embeddings.py                # BAAI/bge-m3 dense/sparse/ColBERT embedder
├── embed_demo.py                # Standalone BGE-M3 embedding demo
├── vector_store.py              # Qdrant collection adapter & payload builder
├── index_chunks.py              # CLI to embed JSONL chunks into Qdrant
├── docker-compose.vector-db.yml # Local Qdrant service definition
└── qdrant_storage/              # Persistent Qdrant data volume

retrieval_methods/
├── tests/                       # Retrieval unit tests
├── dense_retrieval.py           # Dense cosine retrieval over Qdrant
└── search_chunks.py             # CLI search over indexed chunks
```

## Dataset folders

```text
data/
  docs/
    banking laws/
    Circulars/
    Monetary Policy Committee/
    Regulations Book/
  jsons/
    banking laws/
    Circulars/
    Monetary Policy Committee/
    Regulations Book/
contextual retrieval/
  baseline/          # 553 individual chunk JSON files, grouped by source
  contextualized/    # 553 matching files with generated context
  chunked/           # Combined JSONL versions for bulk processing
  reports/           # Validation and review artifacts
```

Raw PDFs and complete source JSON documents are separate from all chunk outputs.
See [raw-data notes](data/README.md) and [chunk handoff](contextual%20retrieval/README.md).
Only 19 PDFs are available locally; Circulars and Regulations Book PDF folders are placeholders.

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

Start the local vector database (Docker Desktop must be running) from the repository root:

```bash
docker compose -f embedding/docker-compose.vector-db.yml up -d
python -m embedding.index_chunks --recreate
```

The default command embeds `contextual retrieval/chunked/dataset_b.contextualized.jsonl`,
upserts its frozen chunk IDs into Qdrant's `finroute_chunks` collection, and
verifies that the saved point count matches the input. Use `--original-text` to
index the baseline text without generated context, or `--chunks` to index a
different JSONL chunk export.

## Search the indexed chunks

With Qdrant running, query the same BGE-M3 model against the stored vectors:

```bash
python -m retrieval_methods.search_chunks "ما هي شروط ترخيص البنوك في مصر؟" --device cuda
```

The command prints the highest-scoring original chunks together with their
source document and page metadata. Add `--json` for complete machine-readable
payloads.

If BGE-M3 was downloaded into the project cache, set the same cache location in
each new PowerShell session before indexing or searching:

```powershell
$env:HF_HOME = "D:\FinRoute\model_cache"
```
