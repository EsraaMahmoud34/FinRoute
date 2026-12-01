# FinRoute contextual retrieval — completed Codex experiment

## Final handover

- Dataset A: `data/final_contextual_retrieval/dataset_a.baseline.jsonl`
- Dataset B: `data/final_contextual_retrieval/dataset_b.contextualized.jsonl`
- Machine report: `data/final_contextual_retrieval/report.json`
- Review sample: `data/final_contextual_retrieval/manual_review_sample.md`
- Included/excluded manifest: `data/final_contextual_retrieval/active_input_manifest.json`

31 active documents: 9 repaired banking laws, 8 circulars, 10 monetary policy
statements and 4 regulation chapters. Document languages: 26 Arabic and 5 English.
553 baseline chunks and 553 Codex-generated contextualized chunks. No missing or
failed contextualizations remain. No previous external-API contexts were reused.

## Method

The local `C:/external/bge-m3-tokenizer/sentencepiece.bpe.model` is sufficient;
SentencePiece loads locally with no special tokens, model weights or embeddings.
The model-file SHA256 is recorded in baseline validation. Retrieval lengths use
BGE-M3 tokens; actual Codex-session input/output token usage is not exposed and is
not inferred from BGE counts. Wordpunct is not a production fallback.

Target retrieval size:512 BGE tokens; overlap target64; actual maxima512/64.
Corpus:112595 BGE tokens. Short structural units/articles are retained rather than
filled to512. Original source slices and ordering are preserved. Heading metadata
and Arabic/English legal markers determine hierarchy; bounded windows are labeled.
Scopes are prepared deterministically and saved separately from final retrieval
text. Their hashes identify shared context. The exact Codex instruction template
is stored in `config/contextual_codex_v1.txt`.

Contexts were authored by the current Codex model through parallel independent
subagents. Each prepared batch supplies shared source once and maps chunk IDs to
individual contexts. Context generation is the only model-inference operation.
All file operations, batching, token counts, concatenation and validation are code.
Actual model identifier is not exposed by the session; start a new experiment
namespace when intentionally changing the Codex model or prompt.

No external API, key, pricing or spending approval is part of this workflow.
Previous API experiments remain separate historical artifacts; the old external
CLI is retired. No source JSON, backup or PDF was modified by this stage.

## Validation and remaining source warning

31 automated tests passed. All553 source spans, recomputed token counts, unique
IDs, ordering, full non-whitespace source coverage, and overlap limits passed.
All original baseline fields exactly equal their contextualized counterparts.
The final text is always `generated_context + "\n\n" + original_text`.

`Circulars/test_01.json` contains corrupted/unreadable extraction. It was retained
as an active supplied document and flagged; missing words or figures were not
invented. Its uncertainty-aware contexts do not repair the underlying source.
This is a source-quality limitation, not a missing contextualization. Review the
warning and representative sample before relying on those passages.

Semantic factual correctness cannot be proved by these deterministic checks.
Contexts average65.00 BGE tokens
(range36–95); this is a retrieval-token proxy, not measured Codex usage.

## Reproduction and resume — no API required

From `document ingestion module`:

```powershell
python -m pip install -r requirements-contextual.txt
python -m src.master preprocess
python -m src.codex_contexts prepare
python -m src.codex_contexts assemble
python -m src.codex_validation
python -m unittest discover -s tests -v
```

Deterministic preprocessing never generates semantic contexts. To regenerate
contexts, open the prepared batch manifest in Codex and apply the supplied prompt
with Codex inference; scripts must not fabricate or template contexts. Saved
`*.contexts.json` mappings are immediately durable; `codex_checkpoint.sqlite3`
journals validated imports. Assembly resumes without regenerating saved contexts.
Baseline/scope/prompt fingerprints reject incompatible cached results. New model,
prompt, source or boundaries require a separate experiment directory. The current
completed datasets can be reproduced byte-for-byte by reassembling saved mappings.
