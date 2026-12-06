# FinRoute — Modular Prototype & Experiment Structure

This document defines the modular, config-driven Python package structure for **FinRoute** so any new chunking, embedding, retrieval, reranking, or routing prototype can be plugged in, tested, and benchmarked without modifying existing pipeline code.

---

## 1. Core Design Pattern

Every pipeline stage uses **Protocols (Interfaces) + a Central Registry + YAML Experiment Configs**:

1. **Interfaces (`core/protocols.py`):** Standard Python `Protocol` / ABC contracts for `BaseParser`, `BaseChunker`, `BaseEmbedder`, `BaseRetriever`, `BaseReranker`, `BaseRouter`, and `BaseGenerator`.
2. **Registry (`core/registry.py`):** A `@register(kind, name)` decorator maps string identifiers (e.g. `"structure_aware"`, `"late_chunking"`, `"bge_m3"`, `"qwen3_0.6b"`) to their implementation classes.
3. **Config-Driven Runs (`configs/`):** A YAML file (with optional CLI overrides) selects which registered components and parameters to run.
4. **Isolated Indexes:** Vector collections and lexical indexes are named deterministically from `(corpus, chunker, embedder, dim, quant)` (e.g., `finroute__circ_inf__late_chunk__qwen3_512`) so experiments never overwrite each other.
5. **Experiment Ledger (`runs/`):** Every evaluation run automatically saves the resolved config, git commit SHA, retrieval quality (`Recall@5/20`, `MRR`, `nDCG@10`), operational cost (`P50/P95 latency`, `GPU-seconds`, `RAM/VRAM`, `index size`), and per-query traces (`per_query.jsonl`).

---

## 2. Lean Prototype Folder Structure

Start with the active layers needed for ingestion, chunking, embeddings, storage, and retrieval evaluation, and add the remaining proposal layers (`routing/`, `generation/`, `api/`) as you reach them:

```text
First Module/
├── pyproject.toml                  # Installable `finroute` package + `finroute` CLI entry point
├── docker-compose.yml              # Local Qdrant (and later Redis / local LLM server)
├── configs/
│   ├── base.yaml                   # Shared paths, Qdrant/DuckDB settings
│   ├── chunkers/                   # structure_aware.yaml, recursive.yaml, sentence.yaml, fixed_500.yaml, late_chunking.yaml
│   ├── embedders/                  # bge_m3.yaml, qwen3_06b_1024.yaml, qwen3_06b_512.yaml
│   └── experiments/                # End-to-end experiment presets
├── src/finroute/
│   ├── core/
│   │   ├── schemas.py              # Canonical Evidence, ChunkRecord, RetrievedItem (with `page_id`)
│   │   ├── protocols.py            # BaseParser, BaseChunker, BaseEmbedder, BaseRetriever, BaseReranker
│   │   ├── registry.py             # @register(kind, name) component registry
│   │   └── config.py               # YAML + CLI config loader & deterministic experiment hash
│   ├── ingestion/                  # PDF (Docling), Arabic table fixer, VLM enricher, organizer, validator
│   ├── chunking/                   # Registered chunkers + contextualizer
│   ├── embeddings/                 # Registered embedders (BGE-M3, Qwen3, etc.)
│   ├── stores/                     # QdrantStore, BM25Store (and later DuckDBStore, CrossRefGraph)
│   ├── retrieval/                  # Specialists, hybrid fusion, rerankers
│   ├── evaluation/                 # Retrieval eval (Option 1 `page_id`), ingestion eval, profiler, tracker
│   ├── cli.py                      # Unified CLI: `finroute ingest | chunk | index | eval`
│   │
│   ├── routing/                    # [Add in next phase] Query features, LightGBM, contextual-bandit, confidence gate
│   ├── generation/                 # [Add in next phase] Local LLM client, DSPy prompts, evidence packager
│   └── api/                        # [Add in next phase] FastAPI service + query cache
├── schemas/                        # FinRoute JSON schemas (v4.2, chunk_input, contextual_chunk)
├── data/                           # Raw documents, extracted JSONs, ground-truth benchmarks
├── contextual retrieval/           # Frozen baseline & contextualized chunk artifacts
├── runs/                           # Auto-generated experiment outputs (never overwritten)
│   └── <timestamp>__<exp_name>/
│       ├── config_resolved.yaml
│       ├── metrics.json
│       ├── per_query.jsonl
│       └── summary.xlsx
└── tests/
    ├── test_contracts.py           # Parameterized contract tests run against EVERY registered chunker/embedder
    └── ...                         # Existing unit & integration tests
```

---

## 3. Mapping Existing Repository Files to the New Structure

| Current Location (`document ingestion module/` & root) | Role | Target Location |
|---|---|---|
| `src/pipeline.py`, `src/docling_extractor.py`, `src/arabic_table_fixer.py`, `src/vlm_enricher.py`, `src/organizer.py`, `src/validator.py` | PDF parsing, Arabic RTL table fixing, VLM enrichment, page routing, schema validation | `src/finroute/ingestion/` |
| `config/settings.py`, `config/*.json`, `config/*.txt` | Ingestion settings & contextualization prompt/config files | `configs/` |
| `schemas/*.json` | FinRoute v4.2, `chunk_input`, and `contextual_chunk` schemas | `schemas/` |
| `evaluation/compare_folders.py`, `evaluation/export_excel.py`, `results/` | Extraction ground-truth comparison & Excel reporting | `src/finroute/evaluation/ingestion_eval.py` (outputs stay in `results/`) |
| `src/master.py`, `src/chunking.py`, `src/chunking_strategies.py` | Document normalization + `structure_aware`, `recursive`, `sentence`, `fixed_character` chunkers | `src/finroute/chunking/` (each registered by name) |
| `src/codex_contexts.py`, `src/codex_validation.py`, `src/contextualize.py`, `src/context_checkpoint.py`, `src/context_providers.py`, `src/export_chunk_files.py` | Contextual retrieval enrichment, checkpoints, validation, per-chunk export | `src/finroute/chunking/contextualizer.py` |
| `src/embeddings.py`, `src/embed_demo.py` | `BAAI/bge-m3` embedding wrapper & demo | `src/finroute/embeddings/bge_m3.py` |
| `src/vector_store.py`, `src/index_chunks.py`, `src/search_chunks.py`, `docker-compose.vector-db.yml` | Qdrant persistence, chunk indexing, query search CLI | `src/finroute/stores/qdrant_store.py` + `src/finroute/cli.py` + `docker-compose.yml` |
| `tests/test_chunking_strategies.py`, `tests/test_codex_contexts.py`, `tests/test_contextual.py`, `tests/test_embeddings_chunks.py`, `tests/test_master.py` | Existing unit & validation tests | `tests/` (preserved + extended with `test_contracts.py`) |
| `data/`, `contextual retrieval/` | Raw PDFs/JSONs and frozen chunked datasets | Kept in place (referenced via `configs/base.yaml`) |

---

## 4. Workflow for Adding & Testing Any New Prototype Method

1. **Implement & Register:** Create a module (e.g., `src/finroute/chunking/late_chunking.py` or `src/finroute/embeddings/qwen3.py`) implementing `BaseChunker` or `BaseEmbedder` and decorate it with `@register(...)`.
2. **Verify Contracts Automatically:** Run `pytest tests/test_contracts.py` — the parameterized suite automatically checks schema validity, `page_numbers` & `source` preservation, deterministic IDs, and non-whitespace coverage for every registered plugin.
3. **Run & Record Benchmark:** Add a YAML config in `configs/experiments/` (or pass CLI flags) and run `finroute eval --config ...` to index into an isolated collection and save `metrics.json`, `per_query.jsonl`, and `summary.xlsx` under `runs/`.
