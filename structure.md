Finroute Project Structure
Directory Layout
finroute/
├── pyproject.toml                  # Installable package + `finroute` CLI entry point
├── docker-compose.yml              # Qdrant, Redis (query cache), local LLM (vLLM/llama.cpp)
├── configs/
│   ├── base.yaml                   # Shared paths, Qdrant/DuckDB/Redis URLs
│   ├── chunkers/                   # structure_aware.yaml, fixed_500.yaml, late_chunking.yaml, ...
│   ├── embedders/                  # bge_m3.yaml, qwen3_06b_1024.yaml, qwen3_06b_512.yaml
│   └── experiments/                # End-to-end experiment presets (ablations, router runs)
├── src/finroute/
│   ├── core/
│   │   ├── schemas.py              # Pydantic Canonical Evidence, ChunkRecord, RetrievedItem
│   │   ├── registry.py             # @register("chunker"|"embedder"|"retriever"|"router", name)
│   │   └── config.py               # YAML + CLI override loader & config hash generator
│   ├── ingestion/                  # Esraa: PDF (Docling), DOCX, XLSX (openpyxl), pluggable OCR, VLM
│   ├── chunking/                   # Esraa: structure_aware, fixed, recursive, sentence, late_chunking, contextualizer
│   ├── embeddings/                 # Yousef: BGE-M3, Qwen3-Embedding-0.6B (Matryoshka + quantization)
│   ├── stores/                     # Ahmed: QdrantStore, BM25Store, DuckDBStore, CrossRefGraph, VisualStore
│   ├── retrieval/                  # Omar & Yousef: specialists, hybrid fusion, Qwen3-Reranker-0.6B
│   ├── routing/                    # Omar: query features, static baselines, LightGBM, contextual-bandit, confidence gate
│   ├── generation/                 # Local LLM client, DSPy prompt optimization, evidence packager
│   ├── evaluation/                 # Raneem: metrics (Recall@k, MRR, nDCG, completeness), profiler, tracker
│   ├── api/                        # Ahmed: FastAPI service + query cache
│   └── cli.py                      # `finroute ingest | chunk | index | eval | serve`
├── data/                           # Raw docs, canonical JSONs, benchmarks (gitignored binaries, tracked manifests)
├── runs/                           # Auto-saved per experiment (never overwritten)
│   └── 2026-12-05__qwen3_512__late_chunk/
│       ├── config_resolved.yaml    # Exact config + git commit SHA
│       ├── metrics.json            # Recall@5/20, MRR, nDCG@10, P50/P95 latency, GPU-sec, index MB
│       ├── per_query.jsonl         # Per-query retrieved page_ids, scores, route, latency (feeds router training!)
│       └── summary.xlsx            # Auto-exported comparison sheet
└── tests/
    ├── test_contracts.py           # Parameterized test: EVERY registered chunker/embedder must pass!
    └── ...                         # Unit & integration tests