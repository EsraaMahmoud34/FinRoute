"""
Quick demo / smoke test for the embeddings module.

Run:
    python embed_demo.py

What it does:
  1. Loads BGE-M3 (first run downloads ~2 GB).
  2. Embeds every FinRoute JSON in  output/ .
  3. Runs a sample Arabic query and finds the most similar blocks.
  4. Saves all embeddings to  embeddings_output/  as JSON.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embedding.embeddings import Embedder, BlockEmbedding

# ─── Paths ───────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
EMBEDDINGS_DIR = BASE_DIR / "embeddings_output"
EMBEDDINGS_DIR.mkdir(exist_ok=True)

# ─── Sample queries to test retrieval ────────────────────────────────
SAMPLE_QUERIES = [
    "ما هي شروط ترخيص البنوك في مصر؟",
    "إجراءات إلغاء الترخيص",
    "What are the requirements for opening a bank branch?",
]


def cosine_sim(a: list[float], b: list[float]) -> float:
    a_arr, b_arr = np.array(a), np.array(b)
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr) + 1e-10))


def main():
    print("=" * 60)
    print("BGE-M3 Embedding Demo")
    print("=" * 60)

    # 1. Init
    t0 = time.time()
    embedder = Embedder(return_colbert=False)  # dense + sparse only
    print(f"\nModel loaded in {time.time() - t0:.1f}s\n")

    # 2. Embed all documents
    json_files = sorted(OUTPUT_DIR.glob("*.json"))
    if not json_files:
        print(f"No JSON files found in {OUTPUT_DIR}")
        return

    all_blocks: list[BlockEmbedding] = []

    for jf in json_files:
        print(f"Embedding: {jf.name}")
        t1 = time.time()
        blocks = embedder.embed_document(jf)
        print(f"  → {len(blocks)} blocks in {time.time() - t1:.1f}s")
        all_blocks.extend(blocks)

        # Save per-document embeddings
        out_path = EMBEDDINGS_DIR / jf.name
        records = []
        for b in blocks:
            records.append({
                "page_no": b.page_no,
                "block_index": b.block_index,
                "block_type": b.block_type,
                "text": b.text,
                "dense": b.dense,
                "sparse": {str(k): v for k, v in b.sparse.items()},
            })
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"\nTotal: {len(all_blocks)} blocks embedded")
    print(f"Embeddings saved to {EMBEDDINGS_DIR}/\n")

    # 3. Sample retrieval
    if not all_blocks:
        return

    print("=" * 60)
    print("Sample Retrieval (cosine similarity on dense vectors)")
    print("=" * 60)

    for query in SAMPLE_QUERIES:
        print(f"\nQuery: {query}")
        q_emb = embedder.encode_single(query)

        scored = [
            (cosine_sim(q_emb.dense, b.dense), b)
            for b in all_blocks
        ]
        scored.sort(key=lambda x: x[0], reverse=True)

        for rank, (score, b) in enumerate(scored[:3], 1):
            snippet = b.text[:120].replace("\n", " ")
            print(f"  #{rank}  score={score:.4f}  [p{b.page_no}/{b.block_type}]  {snippet}…")

    print("\nDone.")


if __name__ == "__main__":
    main()
