# FinRoute Jina v3 late chunking on Kaggle

1. Upload `finroute_late_chunking_inputs.zip` as a **private Kaggle Dataset**; let Kaggle extract it.
2. Import `finroute_jina_v3_late_chunking.ipynb` into a Kaggle notebook and attach that Dataset.
3. Enable a GPU accelerator and Internet. Run the cells in order, or use **Save Version → Save & Run All**.
4. Download `finroute_late_chunking_results.zip` from the saved version Output files.

The notebook downloads exact pinned revisions of Jina v3 and its custom model code. It uses the multilingual `retrieval.passage` adapter, processes surrounding source text, and then mean-pools the token representations for the existing 553 structure-aware chunk spans. All 31 source JSONs are required. Original records and their offsets are validated and preserved. It uses no Jina API or generated descriptions.

The input ZIP includes 31 raw JSON documents, the source-path mapping, baseline JSONL, and SHA256 manifest. PDFs and figure images are unnecessary because extracted figure representations already exist in the raw JSONs. No model weights are bundled. The notebook runs an actual-model reference parity test on Kaggle before the dataset pipeline.

## Output

`embeddings.npy` has one 1,024-dimensional float32 vector per line of `chunks.jsonl`. That JSONL retains every original field and adds vector-row and context-window provenance. The ZIP also contains run configuration, source/model fingerprints, a validation manifest, and per-document checkpoints. It excludes model weights and intermediate token vectors.

## Resume and persistence

Each context window is checkpointed atomically. The default macro context size is 8,192 tokens with 256-token sequential overlap. Repeated left-overlap states are discarded before reconstructing the full token-state sequence and pooling (paper Algorithm 2). Prefix/CLS states are included in the first chunk; SEP in the last. OOM stops the run instead of silently changing its configuration. A graceful eight-hour deadline returns a partial ZIP so a notebook version can finish successfully and save its outputs. Shorter deadlines can be configured.

To continue, attach the **previous saved notebook version's Output** as input, or upload and attach the extracted result ZIP as a private Dataset. Keep the original source dataset attached too. Run with the same settings; matching completed chunks are skipped. Checkpoints in a temporary, unsaved session may be lost when Kaggle ends that session. The notebook cannot guarantee persistence without saving a version.

## Verification performed locally

- Notebook JSON schema and compilation of every code cell.
- Notebook's embedded algorithm matches (the installed module additionally registers its pipeline) `src/finroute/chunking/late_chunking.py`.
- All input ZIP file hashes and exact reconstruction of all 31 documents/553 chunk spans.
- Reference-parity and checkpoint tests covering interruptions, fixed macro windows, mismatched inputs, offsets, export validation, and graceful timeout.
- End-to-end processing/export of the real input dataset with a deterministic test encoder.

**Actual Jina model inference and the Kaggle GPU environment have not been executed locally. Ten CPU tests now pass, including numerical agreement with the original repo on controlled token representations. The notebook runs a separate real-Jina parity check on Kaggle.** GPU model download/inference runs when you execute the notebook on Kaggle.

References: https://github.com/jina-ai/late-chunking (reviewed revision `1d3bb02bf091becd0771455e4e7959463935e26c`), https://huggingface.co/jinaai/jina-embeddings-v3.

## Paper/repository verification

See [REFERENCE_AUDIT.md](REFERENCE_AUDIT.md) for the corrected differences, exact source references, test results, and the distinction between reproducing the algorithm and reproducing the published benchmark experiments. The unchanged copied functions are covered by [the upstream Apache-2.0 license](JINA_LATE_CHUNKING_LICENSE.txt).

## Kaggle Python 3.13 dependency fix

The installation cell uses Transformers 4.51.3 and Tokenizers 0.21.4 with `--only-binary=:all:`. The earlier 4.44.2 pin required Tokenizers 0.19.x, which has no CPython 3.13 Linux wheel. If the old cell failed, restart the Kaggle session, import the updated notebook, and run from the first cell. No Rust compiler or model-weight change is required.
