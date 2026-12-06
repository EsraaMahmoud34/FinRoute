# Chunk files

- `baseline/<category>/<source document>/chunk_0001.json`: one original chunk per readable JSON file.
- `contextualized/<category>/<source document>/chunk_0001.json`: the corresponding chunk with its generated context.
- `chunked/`: the original two combined JSONL files plus three additional baseline chunking strategies and their comparison report.
- `reports/`: validation, source manifest, machine report, and manual review sample.

Each chunk folder contains 553 JSON files across 31 source documents. Baseline and contextualized files use matching paths and chunk IDs.
Chunk numbering restarts for each source document; the `chunk_id` field remains the unique identifier.
These are the existing chunks reformatted as individual files; their text, IDs, metadata, and generated contexts were not regenerated or modified.

For embedding, read each file in `contextualized/` and embed its `contextualized_text` value.
For the baseline comparison, read `baseline/` and embed `original_text`.
Use separate vector collections for the two versions. Keep the chunk ID, text, source, and page references with the vector.
The existing indexing command uses `chunked/dataset_b.contextualized.jsonl`, which contains identical records.

`metadata.source` retains the original filename for provenance. Find its current location using `../data/source_paths.json`.
`metadata.page_numbers` identifies the chunk's pages; `metadata.ingestion_pages` describes the full source document.

To recreate individual files from the combined exports, run from the repository root:

```powershell
python -m finroute.chunking.export_chunk_files
```

Raw, unchunked data is in the separate top-level `data/` folder.

## Additional baseline strategies

`chunked/` also contains `dataset_recursive.baseline.jsonl`, `dataset_sentence.baseline.jsonl`, and `dataset_fixed_character.baseline.jsonl`. These are separate experiments over the same normalized documents, with strategy-specific IDs. They have no generated contexts.

See [comparison results](chunked/comparison_report.md) for counts, token statistics, timings, parameters, and validation. Existing individual `baseline/` and `contextualized/` files still represent only the original structure-aware strategy.
