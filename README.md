# FinRoute

Arabic and English financial-document ingestion, deterministic chunking, contextual enrichment, BGE-M3 embeddings and Qdrant search.

## Structure

```text
configs/                 Shared paths, component presets, experiment configs and prompts
src/finroute/
  core/                  Shared contracts, config loading and component registry
  ingestion/             Docling extraction, RTL table repair, VLM and validation
  chunking/              Existing splitters, contextualization and late chunking
  embeddings/            BGE-M3 and the embedding demo
  stores/                Qdrant adapter
  retrieval/             Query embedding and dense search
  evaluation/            Ingestion metrics, chunker comparisons and Excel export
  routing/               Reserved; no implementation yet
  generation/            Reserved; no answer-generation implementation yet
  api/                   Reserved; no service implementation yet
  cli.py                 Command dispatch and indexing orchestration
tests/                   Existing tests and shared architecture/contract checks
data/                    Raw PDFs, canonical JSONs and source-path mapping
contextual retrieval/    Frozen chunk exports and evaluation artifacts
runs/legacy/             Preserved experiment checkpoints, batches and manifests
results/                 Preserved ingestion evaluation reports
notebooks/               Standalone Jina late-chunking notebook and licenses
examples/                Preserved contextualization samples
docs/                    Experiment documentation and migration report
```

The architecture source and complete relocation map are in [the restructuring report](docs/architecture/RESTRUCTURING_REPORT.md).

## Setup

Run from the repository root in your Python environment:

```powershell
python -m pip install -e '.[ingestion,chunking,embeddings,stores,evaluation]'
```

For only offline chunking and evaluation:

```powershell
python -m pip install -e '.[chunking,evaluation]'
```

The existing requirements files remain available. Install the editable package as well (`python -m pip install -e . --no-deps`) when using those lists. Real embedding and VLM runs require their model dependencies and weights.

## Commands

```powershell
finroute --help
finroute ingest
finroute chunk preprocess
finroute contextualize --help
finroute eval --xlsx
docker compose up -d
finroute index --recreate
finroute search "ما هي شروط ترخيص البنوك في مصر؟" --device cuda
python -m unittest discover -s tests -v
```

`python -m finroute` is equivalent to the installed command. `finroute chunk` keeps the existing master runner's stage argument (`preprocess`, `chunk`, etc.). `finroute contextualize` exposes the active Codex batch stages (`prepare`, `assemble`, etc.); the historical external-API CLI remains retired. `finroute compare-chunkers` runs the existing offline comparison. `finroute serve` reports that the API service has not been implemented.

Shared workspace paths and Qdrant defaults come from `configs/base.yaml`; command flags override Qdrant defaults. Existing experiment JSON configs retain their inheritance, validation and command overrides. YAML component presets describe the existing methods; a unified experiment executor is not implemented yet. For an installed wheel outside this checkout, set `FINROUTE_ROOT` to the workspace containing `configs/`, `data/`, and the frozen artifacts. Schema files are bundled in the package.

The default index uses `contextual retrieval/chunked/dataset_b.contextualized.jsonl`. Use `--original-text` for baseline text or `--chunks` for another JSONL file. Stable chunk IDs, source text and metadata are retained.

The structure-aware runner uses the existing local BGE tokenizer at `C:/external/bge-m3-tokenizer`; override it with `--tokenizer`. Set `HF_HOME` before indexing or searching if using a custom model cache.

## Data and experiments

See [raw-data notes](data/README.md), [chunk handoff](contextual%20retrieval/README.md), [the completed Codex experiment](docs/MASTER_EXPERIMENT.md), and [the Jina notebook](notebooks/README.md).

Raw data and frozen retrieval outputs remain separate. Only 19 PDFs are available locally; Circulars and Regulations Book PDF folders are placeholders. Legacy artifacts were preserved during migration; absolute batch paths are rebased in memory without rewriting historical manifests. Use a new output directory for a new experiment.
