# Contextual chunk enrichment

Historical external-API implementation notes. The active workflow uses Codex
in-session inference with no credentials or API calls; see `MASTER_EXPERIMENT.md`.

This stage exports model-independent text for the retrieval team's embedding
pipelines. It implements neither embeddings nor indexing, retrieval, reranking,
answer generation, or retrieval evaluation. Existing PDF ingestion is unchanged.

## Reference implementation

Inspected the downloaded official repository at
`C:\external\anthropic-cookbook`, commit
`8ad5de647d4f0f50c95d74aabc8aa20a3f70cdd3`, specifically
[`capabilities/contextual-embeddings/guide.ipynb`](https://github.com/anthropics/anthropic-cookbook/blob/8ad5de647d4f0f50c95d74aabc8aa20a3f70cdd3/capabilities/contextual-embeddings/guide.ipynb),
cells 18 and 20. The reference repository was not modified.

Adapted its document/chunk prompt separation, succinct-context prompt,
Anthropic `cache_control` breakpoint on the full document, cache token accounting,
threaded chunk processing, and `context + "\n\n" + original chunk` export.
The vector database, embedding, and search code was deliberately not imported.
See `../ANTHROPIC_COOKBOOK_LICENSE.txt` for attribution and the MIT license.

The provided key is a Gemini key. The default implementation therefore uses
Gemini's native API and cachedContents while retaining a native Anthropic provider
with the original cache-breakpoint technique. Switching providers changes the
generated context, not the baseline chunk boundaries or IDs.

## Setup

Python 3.10+; only the existing `jsonschema` dependency is needed for this stage:

```powershell
cd 'C:\finroute\FinRoute'
python -m pip install -r requirements-contextual.txt
$env:GEMINI_API_KEY = '<your Gemini API key>'
```

For Claude, set `ANTHROPIC_API_KEY` instead and select
`configs/experiments/contextual_anthropic.json`. Keys are read only from process environment
variables and sent in HTTPS headers. Do not put keys in JSON configs, source,
shell scripts, notebooks, or checked-in files. No SDK-level implicit retries are
used; the retry policy is visible in `src/finroute/chunking/context_providers.py`.

## Review the sample first

```powershell
python -m finroute.chunking.contextualize --config configs/experiments/contextual_sample.json --dry-run
python -m finroute.chunking.contextualize --config configs/experiments/contextual_sample.json
```

The sample selects four real source files from Circulars, Regulations Book, and
the Arabic/English curated monetary policy folders, with two chunks per document.
It excludes the duplicate `out jsons` extraction variants. A dry run makes zero
API calls and exports the identical original chunks. Its token figure is a
conservative UTF-8-byte upper bound, not a model-token estimate or an API quote.

Outputs in `examples/contextual_sample/`:

- `traditional.jsonl`: frozen original text, chunk IDs, and metadata.
- `contextualized.jsonl`: original records plus `generated_context`,
  `contextualized_text`, and a separate `contextualization` provenance object.
- `usage.json`: current run's actual token counts, persistent/cache hits,
  retries, configurable cost estimate, timing, and completion state.
- `review.md`: original chunks alongside live generated contexts, plus review notes.
- `first_run_usage.json` and `resume_usage.json`: sample execution and no-charge reuse evidence.
- `verification.json`: sample consistency, schema, test, and cost checks.
- `context_review_edits.json`: two source-reviewed language edits; original API responses remain in SQLite.
- `second_key_check.json`: the replacement key authenticated, but explicit-cache creation had an uncertain outcome and was not retried.

Full dataset processing has **not** been started. After reviewing the sample:

```powershell
python -m finroute.chunking.contextualize --config configs/experiments/contextual.json --full-dataset
```

Without `--full-dataset`, the configured sample limits remain in force. Change
`include` to choose categories/versions. Duplicate document IDs are rejected rather
than silently mixing different source versions. Missing/unmatched input patterns
do not create fabricated sample data; review `input_files` in the run manifest.

## Stable boundaries and metadata

There was no existing chunker in this repository. `src/finroute/chunking/chunking.py` provides one
shared baseline: ordered parsed blocks joined with two newlines, deterministic
character windows (default 1,400 characters, 200 overlap), preferring paragraph,
line, then whitespace boundaries. Overlap starts move to a preceding word boundary
when one exists, so overlap length is approximate. These are **characters, not model tokens**.
Raw table HTML and parsed figure information are retained as source content.

Chunks are exact slices of the complete rendered document string. IDs depend on
source document ID, character offsets, and original text, never provider/model or
generated context. Sampling does not rechunk. Reuse `traditional.jsonl` for all
experiments. Existing frozen chunks can be supplied without changing their IDs,
metadata, or text:

```powershell
python -m finroute.chunking.contextualize --config configs/experiments/contextual.json --chunks-file '<baseline.jsonl>'
```

Every imported chunk must occur verbatim in its source. For repeated identical
text in an oversized document, provide `metadata.char_start`/`char_end` to remove
location ambiguity. Unknown top-level baseline fields are also retained.

The chunking input contract accepts both the original Lite schema and the richer
regulations JSON with extra fields. It does not rewrite source documents or relax
the existing ingestion validator. `metadata.ingestion_metadata` preserves original
document-level fields including links/custom properties. Page metadata and empty
blocks are retained, and `ingestion_blocks` contains complete overlapping original
blocks, their page references, offsets, and custom fields.

Context is requested in the chunk's dominant Arabic/English language. The original
chunk is never translated or altered. The context prompt is configurable in
`configs/experiments/contextual_prompt.txt` and includes financial/regulatory grounding rules.

## Configuration and oversized documents

Config paths resolve relative to the config file, independently of the shell's
working directory. `extends` allows sample-specific overrides. Configure provider,
model, directories, include patterns, prompt, context word/token limits, model
context window, chunk dimensions, concurrency, retry/backoff/timeout policy,
checkpoint, remote cache thresholds/TTL, pricing, sample limits, and dry-run mode.
CLI flags override directories, model, concurrency, limits, and checkpoint.

Each live request is preflighted using the provider's native token-count endpoint;
counts are stored persistently. The maximum generated token budget and a safety
margin are reserved. For documents exceeding `context_window`, the runner selects
the complete heading-defined section(s) covering the unchanged chunk. If a section
is still too large, it expands a window around the chunk at parsed-block boundaries
within that section. If even a single source block is too large, the original
chunk is the minimum section fragment. If that cannot fit, processing stops.

The prompt explicitly labels every section/window fallback; output provenance
records its exact document offsets and type. No document is silently truncated,
and no chunk is resized to make contextual retrieval fit. A section fallback cannot
supply facts from omitted sections; use a larger-context model when that matters.

## Caching, retries, and crash recovery

- SQLite WAL with full synchronous commits stores response bodies, contexts,
  token counts, and remote cache descriptors. Hashes include provider, model,
  complete source scope, prompts, language, and generation limits.
- Identical requests share a per-key lock; a process-level checkpoint lock prevents
  concurrent CLI writers. The first chunk warms each distinct source-prefix cache
  before its remaining chunks execute concurrently.
- Anthropic receives the full document as a cached prefix and the original chunk
  as a separate uncached block, matching the cookbook. Cache minimums/TTL still
  depend on the selected model.
- Gemini creates/reuses an explicit cachedContents resource when eligible. Short
  prompts or account/model tiers without explicit caching retain the same document
  prefix and use implicit caching. `implicit_cache_prefixes` reports this fallback;
  only returned cache-token usage is counted as a cache hit. Remote caches expire
  after the configured TTL; descriptors survive restarts.
- Known transient HTTP/rate-limit errors use exponential backoff, jitter, and
  `Retry-After`. Authentication/input errors fail immediately.
- Completed raw responses are persisted **before** context validation/export.
  A crash after export failure resumes without a new generation call.
- If the connection dies or the process crashes after a request is sent but before
  its response is durably saved, no client can guarantee whether the provider
  charged it. This runner marks the outcome uncertain and **stops rather than
  automatically rebilling**. Inspect the provider usage/checkpoint before explicitly
  using `--retry-uncertain`; that flag can incur a duplicate charge. Known server
  errors may also be retried by policy, so there is no absolute provider-side
  exactly-once billing guarantee.
- Invalid, refused, truncated, wrong-language, overlong, or unsupported-numeric
  contexts are not exported or automatically regenerated. Their paid responses
  remain in the checkpoint for inspection. Edit the prompt/model deliberately to
  generate a new request, or repair/review the retained result manually.
- Source-reviewed contexts can be marked `reviewed` in the checkpoint using
  `Checkpoint.save_request(key, 'reviewed', context=...)`. Record every edit and its
  source justification separately. Resume validates and reuses the reviewed context,
  labels the export, and retains the original provider response unchanged. The
  sample includes two language-only edits in `context_review_edits.json`.

Output files are written through fsynced temporary files and atomic replacement.
An interrupted run can resume from durable responses even before any final JSONL
has been exported. Original text, metadata, and contextualized concatenation are
checked again before export. The checkpoint contains document text/model responses,
so treat it as part of the dataset rather than a public application log.

## Usage and cost estimates

Each run reports uncached input, output (including Gemini thinking tokens), cache
reads/writes, API generations, persistent hits, explicit cache reuse, retries,
elapsed seconds, and estimated generation cost. Explicit Gemini cache storage is
reported separately as an upper bound for the full configured TTL. A cache-only
resume has zero new generation cost, and does not pretend cached historical tokens
were billed again. Provider caching is not guaranteed for short/expired prefixes.

All rates are configurable USD per million tokens (storage per million token-hours).
Defaults were checked on 2026-11-28 against
[Google pricing](https://ai.google.dev/gemini-api/docs/pricing) and
[Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing).
Gemini 3.5 Flash-Lite is configured at $0.30 input, $2.50 output, $0.03 cache reads,
and $1.00 cache storage per million token-hours. Claude Haiku 4.5 is configured at
$1 input, $5 output, $0.10 cache reads, $1.25 five-minute cache writes.
Update rates together with the selected model/TTL. These are estimates, not bills;
free tiers, taxes, discounts, and future rate changes are not inferred.

Native caching references:
[Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching),
[Gemini](https://ai.google.dev/api/caching).

## Tests and practical limits

```powershell
python -m unittest discover -s tests -v
```

Tests cover stable/lossless chunking, extended metadata, frozen baseline IDs,
Arabic language handling, unsupported numeric references, context windows,
persistent/remote caching, parallel duplicate suppression, rate limits, uncertainty,
process locks, response journaling, and restart after a simulated export crash.

Grounding instructions and numeric/language/length checks reduce errors; they
cannot prove that every model-generated statement is entailed by the source.
Review the real sample before approving full processing. Reuse the resulting
contextualized JSONL for both embedding models; generating contexts twice would
confound the comparison.
