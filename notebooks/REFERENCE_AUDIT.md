# Late chunking reference audit

## References actually inspected

- [Research paper, version 3, 7 July 2025](https://arxiv.org/html/2409.04701v3): Algorithms 1 and 2; Sections 3.1, 3.2, 4.1 (including non-context tokens), 4.3, 4.4, 4.5; Appendix A.2. Version 1 was also checked to distinguish the original English-model experiment from the revised evaluation that includes Jina v3.
- [Original repository](https://github.com/jina-ai/late-chunking/tree/1d3bb02bf091becd0771455e4e7959463935e26c), pinned commit `1d3bb02bf091becd0771455e4e7959463935e26c`. This equals the upstream main head observed during the audit.
- `chunked_pooling/__init__.py`: `chunked_pooling`.
- `chunked_pooling/mteb_chunked_eval.py`: `_embed_with_overlap`, `_calculate_annotations`, `_extend_special_tokens`, `_normalize`, retrieval evaluation.
- `chunked_pooling/wrappers.py`: Jina v3 passage/query adapters and instructions.
- `chunked_pooling/chunking.py`, `run_chunked_eval.py`, `examples.ipynb`, `tests/test_api.py`, package requirements, and LICENSE.

## Corrections to the first notebook

| Item | First notebook | Corrected notebook |
|---|---|---|
| Instruction and special-token pooling | Excluded from every chunk | Unchanged upstream `_extend_special_tokens`: instruction/CLS included in first chunk, SEP in last |
| Long-document context | Centered window chosen independently for unfinished chunks | Sequential macro windows; repeat left context, discard repeated overlap states, concatenate retained states before chunk pooling |
| Chunk crossing a macro boundary | Avoided crossing by changing the window | Pools across the reconstructed token-state sequence |
| Model-input tokenization | Separately encoded instruction/source IDs | Tokenizes instruction + document jointly, as upstream; verifies cue translation exactly matches the tokenizer IDs |
| Context defaults | 4,096 tokens; silent reductions on OOM | 8,192 tokens and 256-token macro overlap; OOM stops with instructions to choose an explicit new configuration |
| Pooling arithmetic | Custom float32 mean | Unchanged upstream `chunked_pooling` sum/divide/cast order, then normalization |
| Resume | Chunks from independent windows | Atomic token-window caches followed by compact completed-document checkpoints |

The corrected sequence matches the inference operations in Algorithms 1/2 and the pinned reference functions. Jina v3 uses `retrieval.passage` for documents and `retrieval.query` for search. Copied upstream functions retain their Apache-2.0 license in `JINA_LATE_CHUNKING_LICENSE.txt`.

## What remains an intentional FinRoute configuration

This is an application of the published inference method, **not a reproduction of every published experiment**:

- Your 31 Arabic/English documents and existing 553 structure-aware boundaries remain unchanged. The benchmark uses other datasets and also evaluates 256-token, five-sentence, and semantic boundaries. Existing chunk overlap is retained; it is not silently replaced with the benchmark boundary settings.
- No additional training or benchmark-labelled retrieval evaluation is performed. In particular, the separate span-pooling fine-tuning experiment is not claimed.
- Model/code revisions are pinned to the public Jina v3 checkpoint, rather than asserting access to the authors' unpublished experiment state.
- FP16 GPU inference and CPU pooling are selected for Kaggle memory. They implement the same token selection and reduction but do not promise bitwise identity with different hardware/dtypes.
- Persistence, input validation, source metadata, packaging, and graceful stopping are additional engineering. They do not alter which retained token states are pooled.

## Verification

`tests/test_late_chunking.py` checks original-function AST equality, special-token inclusion, CPU float32/float16 numerical pooling, and full token-state reconstruction against the original `_embed_with_overlap` using the same deterministic model. The long-document test includes chunks crossing macro boundaries. Checkpoint tests cover interruptions, imported partial caches, changed source files, timeout, and refusal to silently change context on OOM.

The notebook also includes `verify_reference_model(encoder)`. On Kaggle, after downloading the actual Jina v3 weights, it:

1. Fetches the exact upstream source revision and verifies source SHA256 hashes.
2. Extracts the original pooling, annotation, and overlap functions without importing the repo's unrelated evaluation dependencies.
3. Runs those functions and the notebook pipeline on the same loaded Jina weights and Arabic/English fixture, with whole-document and forced multi-window cases.
4. Checks numerical agreement (`atol=3e-4`, `rtol=3e-3`, minimum cosine 0.99999); stops before your dataset if it fails.
5. Saves its measured results as `reference_verification.json` in the downloadable output.

**Actual Jina-weight/GPU parity is not claimed as already executed locally.** The notebook performs that check on Kaggle. Passing parity is implementation evidence, not proof of retrieval quality on FinRoute; that needs labelled questions and relevance judgments.

## Local audit result

All **10 tests passed, with no skips**, using CPU PyTorch. Float32/float16 pooling and sequential token-state assembly matched the reference arrays exactly on the controlled test cases. Notebook schema, cell compilation, and embedded-source synchronization also pass. See `reference_audit_results.json`. Actual pretrained Jina/GPU results remain a required Kaggle preflight rather than a claimed local result.

The actual pinned Jina v3 tokenizer was also downloaded and checked against **all 31 real documents and all 553 chunks**: joint instruction/source token IDs, first/last-token policy, and character-to-token cue translation pass. The corrected sequential pipeline also completed an end-to-end export of the full dataset with a deterministic test encoder; its final ZIP contains no intermediate token caches.
