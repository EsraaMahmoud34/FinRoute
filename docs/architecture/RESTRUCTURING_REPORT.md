# FinRoute architecture restructuring

Completed in the working tree on `experimental-structure`. No commit, push, merge, checkout or staging operation was performed. Existing untracked late-chunking code, tests, notebook, schemas and examples were included and preserved.

## Source of truth and inventory

The supplied [architecture](target-structure.md) is copied verbatim from `C:/finroute/finroute_project_structure.md`.

- [Previous complete directory tree](previous-tree.txt)
- [Updated complete directory tree](updated-tree.txt)
- [Every relocated file: old path → new path](relocations.csv) — 1,444 entries, including ignored local experiment/report artifacts
- [Machine-readable relocation map](relocations.json)
- [Every created, relocated and modified file, with reasons](changes.csv)
- [Original file SHA256 inventory](before-files.json)
- [Validation results](validation.json) and [test log](tests.log)

Trees exclude Git internals, virtual environments, bytecode and generated packaging files. The full trees list individual data/artifact files; the trees below summarize their directories.

## Previous tree

```text
FinRoute/
├── README.md
├── document ingestion module/
│   ├── config/                  settings.py, experiment JSONs and prompts
│   ├── schemas/                 five JSON schemas
│   ├── src/                     flat ingestion/chunking/embedding/store/CLI modules
│   ├── evaluation/              compare_folders.py, export_excel.py
│   ├── tests/                   five tracked files plus untracked late-chunking tests
│   ├── data/                    historical experiment state
│   ├── results/                 local evaluation reports
│   ├── results.zip
│   ├── examples/                untracked contextual sample
│   ├── notebooks/               untracked standalone Jina experiment
│   ├── docker-compose.vector-db.yml
│   ├── requirements*.txt
│   ├── ANTHROPIC_COOKBOOK_LICENSE.txt
│   └── *.md
├── data/                        raw/canonical data and source mapping
├── contextual retrieval/        frozen chunk outputs and reports
└── dataset_backups/              pre-existing untracked backups
```

## Updated tree

```text
FinRoute/
├── pyproject.toml
├── docker-compose.yml           existing Qdrant service
├── configs/
│   ├── base.yaml
│   ├── chunkers/                existing-method YAML presets
│   ├── embedders/bge_m3.yaml
│   ├── experiments/             relocated JSON presets
│   └── prompts/                 unchanged prompt contents
├── src/finroute/
│   ├── core/                    config.py, registry.py, schemas.py, schema_files/
│   ├── ingestion/               existing ingestion implementation and schemas/
│   ├── chunking/                existing splitters, contexts, checkpoints, late chunking
│   ├── embeddings/              bge_m3.py, embed_demo.py
│   ├── stores/                  vector_store.py
│   ├── retrieval/               search_chunks.py
│   ├── evaluation/              ingestion_eval.py, export_excel.py, chunking_eval.py
│   ├── routing/                 package directory only
│   ├── generation/              package directory only
│   ├── api/                     package directory only
│   ├── cli.py
│   └── __main__.py
├── tests/                       all six existing test files plus test_contracts.py
├── data/                        retained
├── contextual retrieval/        retained
├── dataset_backups/              retained
├── runs/legacy/                 preserved experiment state
├── results/                     preserved reports and archive
├── examples/                    preserved samples
├── notebooks/                   preserved standalone notebook and licenses
├── docs/                        relocated docs and this audit/report
├── requirements*.txt
└── ANTHROPIC_COOKBOOK_LICENSE.txt
```

## Relocations, splits and other changes

The complete inventory is in [changes.csv](changes.csv); [relocations.csv](relocations.csv) enumerates every old path → new path.

Three responsibility splits were necessary:

1. `embeddings.py` → `embeddings/bge_m3.py` plus its unchanged `EmbeddingResult`, `BlockEmbedding` and `ChunkEmbedding` dataclasses in `core/schemas.py`.
2. `chunking.py` → `chunking/chunking.py` plus its unchanged `Document` dataclass in `core/schemas.py`.
3. `chunking_strategies.py` → splitting algorithms remain in `chunking/`; existing comparison runner, validation, statistics and report-writing functions move to `evaluation/chunking_eval.py`.

The existing index runner moved into `cli.py`; the existing search runner moved to `retrieval/`. Existing algorithm bodies, stable IDs, metadata retention, validation and paid-response checkpoint behavior were retained. AST checks confirm 18 selected original algorithm/contract definitions are unchanged. The independently executable notebook has identical algorithm/class ASTs to the moved late-chunking implementation after excluding the package-only registration decorator.

Created files provide package initialization, the console entry point, shared configuration/registry, presets and contract checks. New empty architectural components are packages containing only a descriptive initializer. No existing implementation was deleted. Generated bytecode and empty remnants of the old package directory were removed. The old nested ignore file is preserved at `docs/architecture/legacy-module.gitignore` for audit; active ignore rules are consolidated at the root.

The embedding demo now reads canonical data and writes under `runs/`, preserves source subdirectories, and no longer creates output folders at import time. Experiment config paths were rebased. The Anthropic historical preset previously pointed at a nonexistent pre-consolidation banking-law location; it now selects canonical `data/jsons/banking laws/*.json`. That preset's external-API CLI remains retired.

## Imports, dependencies and entry points

- Replaced old `src.*`, `config.settings`, bare `embeddings`, and top-level evaluation imports with `finroute.*` package imports. Updated test patches and documentation commands.
- Storage imports `ChunkEmbedding` from `core`, so importing storage no longer loads the embedding implementation or optional model library.
- `FlagEmbedding` is imported only when constructing a real BGE model. Contract tests, payload code and CLI help do not need model weights or optional inference libraries.
- Package schemas load relative to installed package files. Workspace paths resolve through `FINROUTE_ROOT`, checkout discovery or the current workspace.
- Base workspace/Qdrant settings load from `configs/base.yaml`; existing CLI flags override Qdrant defaults. The YAML loader accepts explicit mapping overrides and generates stable configuration hashes. Existing JSON experiment inheritance and validation remain in their implementation.
- The registry exposes existing chunkers and BGE-M3 without importing model backends eagerly. Three thin adapters apply existing range splitters to the unchanged record builder. Registered callables retain native signatures; late chunking remains a joint encoding/pooling pipeline.
- `finroute ingest | chunk | index | eval | search | contextualize | compare-chunkers` dispatch existing code. `finroute contextualize` uses the active Codex batch stages. `python -m finroute` uses the same dispatcher. `serve` explicitly reports the missing API implementation.
- `pyproject.toml` declares the existing dependencies in component extras and bundles all five schema files. PyYAML is newly declared as a direct dependency for the required YAML configuration loader; it was already installed locally. No new model or service dependency was introduced. Existing requirements files remain available.
- `docker-compose.yml` is the existing Qdrant file moved to the repository root. No database recreation or service launch was performed.

## Architectural violations resolved

- Flat mixed source directory → responsibility-based importable packages.
- Commands tied to a directory containing spaces → installed console entry point and package execution.
- Storage depending on an embedding implementation for shared types → core contracts.
- Evaluation/reporting mixed with splitting algorithms → evaluation package.
- Paths derived from old module depths → shared workspace configuration and packaged schema resources.
- Absolute paths in moved batch manifests → in-memory rebasing, with historical manifest bytes unchanged.
- Tests and runtime imports tied to top-level `src` → installed `finroute` package; tests run from the repository root.
- No regression protection for architectural imports → AST dependency-boundary checks plus resource/registry contract checks.

The architecture drawing has no explicit arrow diagram. The enforced dependency rules interpret its responsibility boundaries as: core has no component implementation imports; ingestion, chunking, embeddings and stores depend on core and their own component; retrieval may use embeddings and stores; orchestration/evaluation may compose components. Lazy registry paths deliberately resolve concrete components on request.

## Missing or incomplete architecture components

These were absent from the existing implementation and were not invented as part of restructuring:

- Routing features, static baselines, LightGBM/bandit routing and confidence gate.
- Specialist/hybrid retrieval, fusion and Qwen reranker. Only existing dense Qdrant query orchestration is present; no reusable specialist retriever is registered.
- Qwen embedding variants, Matryoshka/quantization presets and adapters.
- BM25Store, DuckDBStore, CrossRefGraph and VisualStore.
- Answer generation, local LLM client, DSPy optimization and evidence packaging.
- FastAPI service, query cache and Redis integration.
- Retrieval Recall/MRR/nDCG/completeness metrics, general profiler/tracker and immutable per-run artifact orchestration. Existing ingestion/chunk-comparison metrics remain available.
- A single experiment executor consuming every YAML component preset; existing runners retain native settings and argument parsers.
- Architecture-named Pydantic Canonical Evidence, ChunkRecord and RetrievedItem contracts. Their exact fields/versioning are unspecified; existing dataclasses, JSON dictionaries and JSON-schema validation remain unchanged instead of changing accepted payloads.
- Explicit openpyxl ingestion adapter and pluggable OCR API. Existing Docling code is preserved; no new format/adapter guarantee is asserted.
- Redis/local-LLM compose services and DuckDB/Redis URL settings; there is no existing implementation to configure.

## Assumptions and explicit interpretations

- Existing implementations are the migration scope. The target contains future functionality; missing features remain explicitly incomplete, with required package/config directories created.
- `results/` is retained because the supplied migration table explicitly retains evaluation results, despite its omission from the top-level example tree. Historical experiment state moves to `runs/legacy/`.
- Shared chunk schemas live in `core/schema_files/`; ingestion-version schemas live in `ingestion/schemas/`. This keeps chunking independent of ingestion code while following the mapping's “plus schemas” allowance.
- `index_chunks.py` is orchestration in `cli.py`. `search_chunks.py` is retrieval orchestration in `retrieval/`, matching responsibilities rather than placing model orchestration inside the storage adapter.
- BGE-M3 was renamed from `embeddings.py` to `embeddings/bge_m3.py` to identify its existing implementation; no model was replaced.
- The Jina encoder stays with the existing late-chunking pipeline because its document-context pooling, token windows and checkpoint algorithm form one existing operation. Its standalone notebook remains self-contained and does not require installing FinRoute on Kaggle.
- Historical external-API code and retired-command behavior remain available unchanged behind their moved modules; the new active contextualization command dispatches Codex batches.
- Data, backups and frozen retrieval outputs stay in their original top-level locations. Artifact contents are not regenerated. Legacy absolute paths are resolved in memory when using the batch loader.
- Existing resume/overwrite behavior is preserved. A general never-overwrite run tracker is still missing; the migration does not claim to implement that feature.
- Exact future Pydantic fields and a universal chunker/embedder invocation signature remain ambiguous. Native contracts were retained and documented rather than arbitrarily redesigned.

## Tests and validation

- Correct-directory baseline: 50 tests passed, with one collection error (`FlagEmbedding` missing). An initial root-level baseline invocation also exposed the old working-directory dependency (`src` imports failed).
- Final existing and added tests: **63 passed, zero failures/skips**. This includes real local BGE tokenizer boundary checks, unchanged late-pooling reference checks, interruption/checkpoint tests, all registered chunker/embedder contract checks, dependency boundaries and schema/resource checks. See [tests.log](tests.log).
- Python compilation of `src/` and `tests/`: passed.
- Editable installation and wheel build: passed without downloading dependencies. Wheel contains all five schema files; extracted-wheel import from an unrelated directory passed with `FINROUTE_ROOT` set.
- Console entry point and every implemented command's `--help` from an unrelated directory: passed.
- `serve`: expected exit 2 with an explicit not-implemented error. Retired external-API CLI: expected exit 1 with the existing retirement message. Neither is a regression.
- Direct offline contextualization dry run: four actual documents, eight chunks, zero API calls; output confined to a temporary directory.
- Actual frozen input validation: 31 source documents, 553 chunk spans, all 328 relocated batch files and result mappings resolved successfully.
- Notebook: all code cells compile; algorithm/class ASTs match the moved module apart from package registration.
- Preservation: **2,696 original files accounted for; 2,652 remain byte-identical; 44 changed as documented; zero missing. All 2,631 protected data/experiment artifacts are byte-identical.** All 712 originally tracked relocated files remain visible to Git ignore rules.
- `git diff --check`: passed. Branch remains `experimental-structure`; changes are unstaged.
- A first run of the new registry fixture failed because the fixture omitted the existing required span `section` field. The fixture was corrected; production chunking behavior was not changed.

Full PDF/VLM/BGE/Jina inference and live Qdrant integration were not run: the environment lacks `docling`, `pypdfium2`, `FlagEmbedding` and `qdrant_client`. Existing GPU/model behavior therefore remains a validation limit. No paid API calls or database mutation was used for verification.
