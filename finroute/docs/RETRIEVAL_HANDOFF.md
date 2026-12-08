# FinRoute Retrieval Layer — Router Handoff Guide

This document describes the **Sparse (BM25)**, **Dense (BGE-M3 + Qdrant)**, and **Hybrid (RRF)** retrieval layer implemented on branch `retrieval-bm25-hybrid` and how the Router module consumes it.

---

## 1. Environment & Quick Start

All dependencies live in the isolated virtual environment `finroute/.venv`:

```powershell
cd finroute
docker compose up -d
.\.venv\Scripts\python.exe -m finroute.cli index --device cuda --recreate
.\.venv\Scripts\python.exe -m finroute.cli index-bm25 --recreate
.\.venv\Scripts\python.exe -m finroute.cli plugins
```

`finroute plugins` includes `bm25`, `dense`, `dense_cosine`, `dense_dot`, `dense_euclidean`, and `hybrid` under `retriever`.

---

## 2. CLI Commands

- **BM25 Search (CPU only, never loads BGE-M3):**
  ```powershell
  .\.venv\Scripts\python.exe -m finroute.cli retrieve "قانون 194 لسنة 2020 المادة الرابعة" --mode bm25 --diagnostics
  ```
- **Dense Search (teammate's `finroute search` or `finroute retrieve --mode dense`):**
  ```powershell
  .\.venv\Scripts\python.exe -m finroute.cli search "ما هي شروط ترخيص البنوك في مصر؟" --device cuda
  .\.venv\Scripts\python.exe -m finroute.cli retrieve "ما هي شروط ترخيص البنوك في مصر؟" --mode dense --device cuda --diagnostics
  ```
- **Hybrid Search (BM25 + Dense merged via RRF):**
  ```powershell
  .\.venv\Scripts\python.exe -m finroute.cli retrieve "ما هي شروط ترخيص البنوك في مصر؟" --mode hybrid --device cuda --bm25-k 20 --dense-k 20 --rrf-k 60 --diagnostics --json
  ```
- **Benchmark Evaluation (BM25 vs. Dense vs. Hybrid):**
  ```powershell
  .\.venv\Scripts\python.exe -m finroute.cli eval-retrieval --device cuda
  ```
  Outputs summary tables (`Recall@1/3/5/10`, `MRR`, `nDCG@5/10`, `DocHit@5`, `Mean/P50/P95 ms`), per-category breakdowns, per-query top results, and saves `metrics.json`, `per_query.jsonl`, and `report.md` under `finroute/runs/`.

---

## 3. Python API for the Adaptive Router

Use `RetrievalEngine` (`finroute.retrieval.service`) as the single entry point (wraps `BM25Retriever`, teammate's `DenseRetriever` — including `CosineDenseRetriever`/`DotDenseRetriever`/`EuclideanDenseRetriever` if injected — and `HybridRetriever`):

```python
from finroute.core.schemas import RetrievalFilters, RetrievalRequest
from finroute.retrieval.service import RetrievalEngine

engine = RetrievalEngine(device="cuda")  # Lazy-loads BGE-M3 only when dense/hybrid runs

# 1. Single-strategy retrieval (e.g., cheap BM25 first pass)
bm25_req = RetrievalRequest(
    query="قانون 194 لسنة 2020 المادة الرابعة",
    strategy="bm25",
    limit=5,
    filters=RetrievalFilters(languages=["ar"]),  # optional pre-retrieval filter
)
bm25_resp = engine.retrieve(bm25_req)

# 2. Check router / confidence signals
diag = bm25_resp.diagnostics
# diag.query_language -> "ar" | "en" | "mixed"
# diag.bm25_top1_score, diag.bm25_score_margin (top1 - top2)
# diag.total_ms, diag.bm25_ms, diag.used_gpu

# 3. Evidence-aware escalation: escalate BM25 -> Hybrid WITHOUT re-running BM25
if diag.bm25_score_margin is None or diag.bm25_score_margin < 1.5:
    hybrid_resp = engine.escalate_to_hybrid(
        RetrievalRequest(
            query=bm25_req.query,
            strategy="hybrid",
            limit=5,
            bm25_top_k=20,
            dense_top_k=20,
            rrf_k=60,
        ),
        bm25_resp,
    )
    # hybrid_resp.diagnostics.reused_precomputed_bm25 == True
    # hybrid_resp.diagnostics.sparse_dense_overlap_count / sparse_dense_jaccard
```

### Offline Router Training Data Collection
Use `engine.profile_query(...)` or read `finroute/runs/<run_id>/per_query.jsonl` produced by `eval-retrieval`. Each record contains:
- Quality metrics (`recall_at_5`, `hit_at_5`, `mrr`, `ndcg_at_10`, `doc_hit_at_5`)
- Latency breakdown (`total_ms`, `bm25_ms`, `dense_ms`, `fusion_ms`)
- Compute indicator (`device`, `used_gpu`)
- First-pass routing signals (`query_language`, `bm25_top1_score`, `bm25_score_margin`, `dense_top1_score`, `dense_score_margin`, `sparse_dense_overlap_count`, `sparse_dense_jaccard`)

### Canonical `RetrievedItem` Output Fields
Every item returned across `bm25`, `dense`, and `hybrid` contains:
- `chunk_id`, `document_id`, `score`, `source`, `title`, `page_numbers`, `page_ids`, `original_text`, `metadata`
- `retrieval_method`: `"bm25"` | `"dense"` | `"hybrid_rrf"`
- `channel_scores`: e.g. `{"bm25": 12.4, "dense": 0.78, "rrf": 0.0325}`
- `channel_ranks`: e.g. `{"bm25": 1, "dense": 2}`
