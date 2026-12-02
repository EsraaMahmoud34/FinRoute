# Chunking comparison

All four strategies use the same 31 normalized source documents. Existing structure-aware and contextualized records were preserved byte-for-byte.

| Strategy | Chunks | Average tokens | Min | Max | Token standard deviation | Processing seconds |
|---|---:|---:|---:|---:|---:|---:|
| structure_aware | 553 | 215.70 | 4 | 512 | 173.55 | 3.635 |
| recursive | 267 | 449.56 | 15 | 512 | 87.10 | 0.733 |
| sentence | 268 | 449.14 | 19 | 512 | 91.04 | 9.201 |
| fixed_character | 226 | 564.95 | 58 | 1043 | 151.78 | 0.214 |

Population standard deviation; token counts exclude special tokens.

Wall-clock splitting, token counts, IDs and metadata construction; excludes imports, shared source loading, validation and JSONL I/O. Structure-aware is an in-memory rerun, not its original historical runtime.

## Outputs

- `dataset_a.baseline.jsonl`: unchanged structure-aware chunks.
- `dataset_b.contextualized.jsonl`: unchanged contextualized counterparts of the structure-aware chunks.
- `dataset_recursive.baseline.jsonl`: LangChain RecursiveCharacterTextSplitter, 512 BGE-M3 tokens, target overlap 64; Arabic and English separators, original whitespace retained.
- `dataset_sentence.baseline.jsonl`: complete sentence packing up to 512 BGE-M3 tokens. Arabic and English terminal punctuation is supported; common English abbreviations and decimal numbers are preserved. Unpunctuated final fragments are retained. Oversized sentences use token-boundary windows.
- `dataset_fixed_character.baseline.jsonl`: exact 2,048-character windows, stride 1,792 characters (256-character overlap), final window may be shorter. No token cap.

Sentence overlap policy: Longest complete-sentence suffix up to 64 tokens; zero when no complete suffix fits. Oversized sentences use token-boundary windows with up to 64 tokens of overlap.

Sentence detection is deterministic punctuation-based segmentation, not a linguistic model. It does not resolve every abbreviation or ambiguous OCR punctuation.

## Validation

Every strategy covers the same documents and all non-whitespace source content. Original source slices, Python character offsets, source metadata, page references, and document IDs are verified. Chunk IDs contain a strategy namespace for the three new outputs and do not collide with the existing baseline. Token counts are recomputed from each saved passage. New JSONL files were re-read and compared with the validated records.

The existing structure-aware algorithm was rerun in memory and its complete records matched the saved baseline. Original source hashes match the frozen manifest. Existing combined JSONL files are unchanged. No contextual descriptions, embeddings, or LLM API calls were made.

Tokenizer model SHA256: `cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865`.

Versions: sentencepiece 0.2.3, langchain-text-splitters 1.2.0.

## Reproduction

From `document ingestion module`:

```powershell
python -m src.chunking_strategies
```

The command refuses to overwrite any existing strategy outputs or comparison report. Move the three generated strategy JSONL files and `comparison_report.json` out of `chunked` before a repeat run. Do not move or remove the two original JSONL files.

LangChain reference: https://reference.langchain.com/python/langchain-text-splitters/character/RecursiveCharacterTextSplitter
