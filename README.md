# FinRoute — Budget-Aware Retrieval for Multilingual Financial Documents

**FinRoute** is a modular, self-hosted document ingestion and retrieval platform for bilingual (Arabic & English) Egyptian banking and financial documents. The active codebase lives in the installable `finroute/` Python package and covers:

* **Document Ingestion:** OCR-free Docling PDF parsing to FinRoute v4.2 JSON, Arabic RTL table fixing, optional PaddleOCR-VL figure/page enrichment, and schema validation.
* **Ingestion Evaluation:** Ground-truth vs. extracted JSON metrics (CER/WER, numeric accuracy, reading order, table structure, figure detection) with Excel report export.
* **Chunking & Contextual Retrieval:** Structure-aware BGE-M3 token chunking (`512` tokens / `64` overlap), offline baseline strategies (`recursive`, `sentence`, `fixed_character`), and API-free Codex contextualization.
* **Embeddings, Vector Store & Search:** `BAAI/bge-m3` embeddings, persistent Qdrant storage, and bilingual semantic search with document/page metadata.
* **Query Routing (Stage 1 & Stage 2):** 3-arm budget-aware query router (`Qwen/Qwen3-0.6B-Base` + LoRA) selecting across `DENSE`, `BM25`, and `HYBRID` retrieval pipelines.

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

## Query Routing Experiments (3-Arm RetrievalRouter)

We trained a budget-aware 3-arm query router (`Qwen/Qwen3-0.6B-Base` + LoRA) to dynamically pick the best retrieval arm per query using the reward objective:

```math
\text{reward}_i = (1 - \lambda)\cdot\text{nDCG@5}_i + \lambda\cdot(1 - \text{latency}^{\text{norm}}_i)
```

### Retrieval Pipeline Settings (Shared Across Both Stages)
* **Arms (`top_k = 5`):**
  * **`DENSE`:** `BAAI/bge-m3` embeddings + Qdrant (`dense_top_k = 20`)
  * **`BM25`:** Bilingual sparse retrieval (`k1 = 1.5`, `b = 0.75`, `bm25_top_k = 20`)
  * **`HYBRID`:** Reciprocal Rank Fusion (`rrf_k = 60`, `bm25_weight = 1.0`, `dense_weight = 1.0`)
* **Router Backbone & LoRA:** `Qwen/Qwen3-0.6B-Base`, `max_length = 128`, `bfloat16`, `r = 16`, `alpha = 32`, `dropout = 0.05` (`q/k/v/o/gate/up/down_proj`), `policy_latency_seconds = 0.015`.

### Stage 1 — Financial Pre-Training (Hugging Face Corpus)
* **Corpus & Data:** `9,562` pages and `13,586` English financial queries across `finreport`, `finslides`, `finqa`, and `convfinqa` (`10,872` train / `1,357` val / `1,357` test, `seed = 42`), indexed in Qdrant (`finroute_hf_test`) and BM25.
* **Training:** `3` epochs, `lr = 1e-4`, `lambda = 0.1`, `T = 0.1`, batch size `8` (`grad_accum = 2`), cosine scheduler.
* **Test Results (`n = 1,357`):**

| System | Type | NDCG | MRR | Recall@5 | Latency (s) | P95 (s) | P99 (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **RetrievalRouter** | Selection | **0.5298** | **0.4704** | **0.7049** | 0.1194 | 0.1861 | 0.2375 |
| BM25 | Base Pipeline | 0.5023 | 0.4418 | 0.6809 | 0.1185 | 0.1814 | 0.2501 |
| Hybrid | Base Pipeline | 0.4885 | 0.4269 | 0.6721 | 0.1769 | 0.2494 | 0.5208 |
| Dense | Base Pipeline | 0.4256 | 0.3783 | 0.5663 | 0.0532 | 0.0726 | 0.0824 |

* **Artifacts:** [router_3arm_stage1.yaml](finroute/configs/experiments/router_3arm_stage1.yaml), [stage1_hf_profiling_colab.ipynb](finroute/notebooks/stage1_hf_profiling_colab.ipynb), [stage1_3arm_training_kaggle.ipynb](finroute/notebooks/stage1_3arm_training_kaggle.ipynb)

### Stage 2 (Exp 1) — Continual Fine-Tuning on Bilingual GP Corpus
* **Corpus & Data:** `3,785` structure-aware chunks (`finroute/contextual retrieval/chunked/dataset_structure_aware.baseline.jsonl`) indexed in Qdrant (`finroute_chunks`) and BM25, profiled on `488` Arabic + English GP queries (`152` `circulars`, `174` `inflation_ar`, `162` `inflation_en`; `392` train / `48` val / `48` test, `seed = 42`).
* **Training:** Continual fine-tuning from Stage 1 LoRA + classifier (`6` epochs, `lr = 3e-5`, `lambda = 0.1`, `T = 0.1`, batch size `8`, `grad_accum = 2`; validation peaked at Epoch 2).
* **Test Results (`n = 48`):**

| System | Type | NDCG | MRR | Recall@5 | Latency (s) | P95 (s) | P99 (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| RetrievalRouter (Stage 1 Zero-Shot) | Selection | 0.6324 | 0.5771 | 0.8125 | 0.0556 | 0.0633 | 0.0639 |
| **RetrievalRouter (Stage 2 Exp 1)** | Selection | **0.6977** | **0.6474** | **0.8542** | 0.0479 | 0.0614 | 0.0629 |
| Hybrid | Base Pipeline | 0.7773 | 0.7090 | 0.9792 | 0.0856 | 0.0978 | 0.1002 |
| BM25 | Base Pipeline | 0.7525 | 0.7025 | 0.9167 | 0.0290 | 0.0403 | 0.0451 |
| Dense | Base Pipeline | 0.6444 | 0.5795 | 0.8333 | 0.0460 | 0.0488 | 0.0525 |

* *Observation:* Fine-tuning gained `+0.0653` NDCG over Stage 1 Zero-Shot, but `lambda = 0.1` suppressed `HYBRID` (`0%` routed) while `18.8%` residual `DENSE` routing kept Exp 1 below static `BM25` and `Hybrid`.
* **Artifacts:** [router_3arm_stage2_exp1.yaml](finroute/configs/experiments/router_3arm_stage2_exp1.yaml), [gp_stage2_queries.json](finroute/data/benchmarks/gp_stage2_queries.json), [stage2_gp_finetuning_kaggle.ipynb](finroute/notebooks/stage2_gp_finetuning_kaggle.ipynb)

### Stage 2 (Exp 2) — Tuned Hyperparameters: From Scratch vs. Stage 1 Continual FT
* **Data:** Same `392` train / `48` val / `48` test split (`seed = 42`) from `stage2_gp_3arms.xlsx`.
* **Training:** Lowered `lambda = 0.01`, sharpened target distribution `T = 0.05`, `lr = 5e-5`, batch size `8` (`grad_accum = 2`), comparing:
  * **`b1` (From Scratch):** Fresh LoRA on `Qwen/Qwen3-0.6B-Base`, `ARM_NAMES = [BM25, HYBRID, DENSE]`, `3` epochs.
  * **`b2` (Stage 1 → Stage 2):** Continual FT from Stage 1 adapter, `ARM_NAMES = [DENSE, BM25, HYBRID]`, `2` epochs.
* **Test Results (`n = 48`):**

| System | Type | NDCG | MRR | Recall@5 | Latency (s) | P95 (s) | P99 (s) | Routing (`BM25 / HYB / DENSE`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Hybrid | Base Pipeline | 0.7773 | 0.7090 | 0.9792 | 0.0856 | 0.0978 | 0.1002 | `0.0 / 100.0 / 0.0` |
| **RetrievalRouter (`b1` Scratch)** | Selection | **0.7733** | **0.7134** | **0.9583** | 0.0706 | 0.1085 | 0.1119 | `43.8 / 41.7 / 14.6` |
| BM25 | Base Pipeline | 0.7525 | 0.7025 | 0.9167 | 0.0290 | 0.0403 | 0.0451 | `100.0 / 0.0 / 0.0` |
| RetrievalRouter (`b2` Stage 1→2) | Selection | 0.7057 | 0.6545 | 0.8750 | 0.0460 | 0.0602 | 0.0793 | `93.8 / 2.1 / 4.2` |
| Dense | Base Pipeline | 0.6444 | 0.5795 | 0.8333 | 0.0460 | 0.0488 | 0.0525 | `0.0 / 0.0 / 100.0` |

* **Artifacts:** [router_3arm_stage2_exp2.yaml](finroute/configs/experiments/router_3arm_stage2_exp2.yaml), [stage2_gp_3arm_exp2_exp3_kaggle.ipynb](finroute/notebooks/stage2_gp_3arm_exp2_exp3_kaggle.ipynb)

### Stage 2 (Exp 3) — 5-Fold Cross-Validation From Scratch (`n = 488` Out-of-Fold)
* **Data & Evaluation:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` stratified by `DATASET` (`3` train / `1` val / `1` test folds per split), collecting all `488` strictly unseen out-of-fold predictions.
* **Training:** Same winning `b1` settings (`Qwen/Qwen3-0.6B-Base` fresh LoRA, `ARM_NAMES = [BM25, HYBRID, DENSE]`, `lambda = 0.01`, `T = 0.05`, `3` epochs, `lr = 5e-5`).
* **Out-of-Fold Results (`n = 488`):**

| System | Type | NDCG | MRR | Recall@5 | Latency (s) | P95 (s) | P99 (s) | Routing (`BM25 / HYB / DENSE`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| BM25 | Base Pipeline | 0.7731 | 0.7292 | 0.9098 | 0.0295 | 0.0429 | 0.0478 | `100.0 / 0.0 / 0.0` |
| Hybrid | Base Pipeline | 0.7570 | 0.7131 | 0.9037 | 0.0876 | 0.1001 | 0.1063 | `0.0 / 100.0 / 0.0` |
| **RetrievalRouter (`c1` 5-Fold CV)** | Selection | **0.7396** | **0.6993** | **0.8770** | 0.0614 | 0.1096 | 0.1201 | `61.3 / 25.2 / 13.5` |
| Dense | Base Pipeline | 0.6547 | 0.6210 | 0.7705 | 0.0464 | 0.0499 | 0.0596 | `0.0 / 0.0 / 100.0` |

* **By Language (`c1`, `n = 488`):** Arabic (`n = 323`): `NDCG = 0.7621`, `MRR = 0.7151`, `Recall@5 = 0.9102`, `Latency = 0.0557s` | English (`n = 165`): `NDCG = 0.6955`, `MRR = 0.6684`, `Recall@5 = 0.8121`, `Latency = 0.0726s`.
* **Artifacts:** [router_3arm_stage2_exp3_cv5.yaml](finroute/configs/experiments/router_3arm_stage2_exp3_cv5.yaml), [stage2_gp_3arm_exp2_exp3_kaggle.ipynb](finroute/notebooks/stage2_gp_3arm_exp2_exp3_kaggle.ipynb)

### Stage 2 Cross-Experiment Comparison & Summary (All 3-Arm Runs)

| Stage 2 Run | Initialization & Key Settings | Eval Set | NDCG | MRR | Recall@5 | Latency (s) |
|---|---|---|---:|---:|---:|---:|
| Stage 1 Zero-Shot | Stage 1 adapter (no GP training) | `n = 48` | 0.6324 | 0.5771 | 0.8125 | 0.0556 |
| Exp 1 (Continual FT) | Stage 1 → Stage 2 (`λ=0.1, T=0.1, 6ep, lr=3e-5`) | `n = 48` | 0.6977 | 0.6474 | 0.8542 | 0.0479 |
| Exp 2 — `b2` (Tuned FT) | Stage 1 → Stage 2 (`λ=0.01, T=0.05, 2ep, lr=5e-5`) | `n = 48` | 0.7057 | 0.6545 | 0.8750 | 0.0460 |
| **Exp 2 — `b1` (Scratch)** | **From scratch (`λ=0.01, T=0.05, 3ep, lr=5e-5`)** | **`n = 48`** | **0.7733** | **0.7134** | **0.9583** | 0.0706 |
| **Exp 3 — `c1` (5-Fold CV)** | **From scratch (`λ=0.01, T=0.05, 3ep, lr=5e-5`)** | **`n = 488` OOF** | **0.7396** | **0.6993** | **0.8770** | 0.0614 |

**Key Takeaways:**
1. **Hyperparameter tuning (`λ = 0.01`, `T = 0.05`, `2–3` epochs, `lr = 5e-5`)** improved Stage 1 continual fine-tuning across every metric (`0.6977 → 0.7057` NDCG, `66.7% → 75.0%` Pick-Best Acc), cut `DENSE` over-routing from `18.8%` to `4.2%`, and prevented post-Epoch-2 overfitting.
2. **Direct bilingual training from `Qwen/Qwen3-0.6B-Base` (`b1 = 0.7733`) substantially outperformed Stage 1 continual FT (`b2 = 0.7057`)** because Stage 1 was trained exclusively on English HF queries whereas ~`67%` of the GP benchmark is Arabic.
3. **5-Fold CV (`c1 = 0.7396` across all `488` queries)** reveals why routing on the current 3 arms has limited headroom: `BM25` is already both the fastest (`29.5 ms`) and highest-scoring static arm (`0.7731`), while standalone `DENSE` (`0.6547`) strictly wins on only `5.1%` (`25/488`) of queries (and `19.1%` `DENSE` routing on `inflation_en` pulled English NDCG to `0.6955` vs Arabic `0.7621`). Future work should introduce a genuinely higher-accuracy, slower 3rd arm (e.g., `HYBRID + Reranker`) and expand the bilingual training set to create a clearer accuracy-vs-latency frontier.

---

## Documentation

* [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) — Modular folder structure & plugin workflow
* [finroute/docs/MASTER_EXPERIMENT.md](finroute/docs/MASTER_EXPERIMENT.md) — Frozen 31-document contextual-retrieval experiment
* [finroute/docs/CONTEXTUAL_RETRIEVAL.md](finroute/docs/CONTEXTUAL_RETRIEVAL.md) — Contextual retrieval pipeline notes
* [finroute/contextual retrieval/chunked/comparison_report.md](finroute/contextual%20retrieval/chunked/comparison_report.md) — Baseline chunking strategy comparison
