"""Resumable Jina-v3 late chunking; also embedded in the standalone Kaggle notebook.

Algorithm reference: https://github.com/jina-ai/late-chunking
Reviewed revision: 1d3bb02bf091becd0771455e4e7959463935e26c
The reference pooling and special-token annotation functions below are copied
unchanged from the pinned Apache-2.0 upstream revision. Algorithms 1/2 of
arXiv:2409.04701v3 are used; existing FinRoute chunk boundaries are retained.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import zipfile
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
from finroute.core.registry import register

MODEL_ID = 'jinaai/jina-embeddings-v3'
MODEL_REVISION = 'ab036b023d30b4d1138c4c3bfa9f0c445ab455d6'
CODE_REVISION = 'bd55a5ec8e6c0fb1d6c26efb4b6a4a74ce8a88d3'
TASK = 'retrieval.passage'
REFERENCE_REVISION = '1d3bb02bf091becd0771455e4e7959463935e26c'
REFERENCE_SOURCE_HASHES = {
    'chunked_pooling/__init__.py': '7ece59a61b1f797a27d89ccf36aeecc8e62e6973807cbac07b18178d4059c5ab',
    'chunked_pooling/mteb_chunked_eval.py': 'cf28e3f11a49b7d450b84486c1ab2b47534199330c89d21a81f810cdab077a29',
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)


def block_text(block):
    # Identical extraction/normalization to finroute.chunking.chunking.block_text/load_document.
    if isinstance(block.get('text'), str):
        return block['text']
    if 'table' in block:
        return block['table'].get('html', '')
    if 'figure' in block:
        return json.dumps(block['figure'], ensure_ascii=False, sort_keys=True)
    return block.get('latex') or ''


def normalized_text(document):
    return '\n\n'.join(text for page in document['pages'] for block in page['blocks']
                       if (text := block_text(block)))


def find_input_files(input_root):
    root = Path(input_root)
    maps = [p for p in root.rglob('source_paths.json') if (p.parent / 'jsons').is_dir()]
    baselines = list(root.rglob('dataset_a.baseline.jsonl'))
    if not maps or not baselines:
        raise FileNotFoundError('Attach the input ZIP as an extracted Kaggle Dataset: data/jsons/, data/source_paths.json, and chunked/dataset_a.baseline.jsonl are required.')
    # Identical duplicates are harmless; different datasets require explicit paths.
    for candidates in [maps, baselines]:
        if len({sha(p.read_bytes()) for p in candidates}) != 1:
            raise ValueError('Multiple different input datasets found; set DATA_ROOT and BASELINE_PATH explicitly.')
    return maps[0].parent, baselines[0]


def load_inputs(data_root, baseline_path):
    data_root, baseline_path = Path(data_root), Path(baseline_path)
    mapping = json.loads((data_root / 'source_paths.json').read_text(encoding='utf-8'))
    records = [json.loads(line) for line in baseline_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not records or len({r['chunk_id'] for r in records}) != len(records):
        raise ValueError('Empty baseline or duplicate chunk IDs')
    grouped = defaultdict(list)
    for index, record in enumerate(records):
        grouped[record['document_id']].append(index)
    documents, hashes, used = {}, {}, set()
    for doc_id, indices in grouped.items():
        sources = {records[i]['metadata']['source'].replace('\\', '/') for i in indices}
        if len(sources) != 1:
            raise ValueError(f'Inconsistent source metadata: {doc_id}')
        source = sources.pop()
        relative = mapping.get(source, source).replace('\\', '/')
        if relative.startswith('data/'):
            relative = relative[5:]
        path = (data_root / relative).resolve()
        if not path.is_relative_to((data_root / 'jsons').resolve()):
            raise ValueError(f'Source outside data/jsons: {source}')
        raw = path.read_bytes()
        parsed = json.loads(raw.decode('utf-8-sig'))
        expected_id = parsed['document'].get('doc_id') or sha(source.encode())[:20]
        if doc_id != expected_id:
            raise ValueError(f'Document ID mismatch: {source}')
        text = normalized_text(parsed)
        coverage = bytearray(len(text))
        previous = -1
        for i in indices:
            record = records[i]
            a, b = record['metadata']['char_start'], record['metadata']['char_end']
            if not (0 <= a < b <= len(text)) or text[a:b] != record['original_text'] or a <= previous:
                raise ValueError(f'Invalid original text/offsets/order: {record["chunk_id"]}')
            coverage[a:b] = b'\1' * (b-a)
            previous = a
        if not all(v or c.isspace() for v, c in zip(coverage, text)):
            raise ValueError(f'Baseline does not cover source: {source}')
        documents[doc_id] = {'text': text, 'indices': indices, 'source': source}
        hashes[source] = {'raw_sha256': sha(raw), 'normalized_sha256': sha(text.encode())}
        used.add(path)
    all_jsons = {p.resolve() for p in (data_root / 'jsons').rglob('*.json')}
    if used != all_jsons:
        raise ValueError(f'JSON input coverage mismatch: {len(all_jsons-used)} unused, {len(used-all_jsons)} unexpected')
    return records, documents, {'baseline_sha256': sha(baseline_path.read_bytes()), 'sources': hashes}


def token_spans(offsets, records):
    starts, ends = [a for a, _ in offsets], [b for _, b in offsets]
    if any(b < a for a, b in offsets) or starts != sorted(starts) or ends != sorted(ends):
        raise ValueError('Tokenizer returned non-monotonic character offsets')
    result = []
    for record in records:
        a, b = record['metadata']['char_start'], record['metadata']['char_end']
        first, last = bisect_right(ends, a), bisect_left(starts, b)
        if first >= last:
            raise ValueError(f'Chunk contains no model tokens: {record["chunk_id"]}')
        result.append((first, last))
    return result


# Upstream Apache-2.0 functions. See notebooks/JINA_LATE_CHUNKING_LICENSE.txt.
def chunked_pooling(
    model_output: 'BatchEncoding', span_annotation: list, max_length=None
):
    token_embeddings = model_output[0]
    outputs = []
    for embeddings, annotations in zip(token_embeddings, span_annotation):
        if (
            max_length is not None
        ):  # remove annotations which go bejond the max-length of the model
            annotations = [
                (start, min(end, max_length - 1))
                for (start, end) in annotations
                if start < (max_length - 1)
            ]
        pooled_embeddings = [
            embeddings[start:end].sum(dim=0) / (end - start)
            for start, end in annotations
            if (end - start) >= 1
        ]
        pooled_embeddings = [
            embedding.float().detach().cpu().numpy() for embedding in pooled_embeddings
        ]
        outputs.append(pooled_embeddings)

    return outputs

def _extend_special_tokens(
    annotations, n_instruction_tokens=0, include_prefix=True, include_sep=True
):
    """Extends the spans because of additional special tokens, e.g. the CLS token
    which are not considered by the chunker.
    """
    new_annotations = []
    for i in range(len(annotations)):
        add_left_offset = 1 if (not include_prefix) or int(i > 0) else 0
        left_offset = 1 + n_instruction_tokens
        left = (
            annotations[i][0] + add_left_offset * left_offset
        )  # move everything by one for [CLS]

        add_sep = 1 if include_sep and ((i + 1) == len(annotations)) else 0
        right_offset = left_offset + add_sep
        right = (
            annotations[i][1] + right_offset
        )  # move everything by one for [CLS] and the last one for [SEP]

        new_annotations.append((left, right))
    return new_annotations


def macro_windows(total_tokens, length, overlap):
    if not 0 <= overlap < length:
        raise ValueError('Macro overlap must be smaller than context size')
    if total_tokens <= length:
        return [(0, total_tokens)]
    # Same index construction as upstream _embed_with_overlap.
    return [(i, min(i + length, total_tokens))
            for i in range(0, total_tokens, length-overlap)]


def save_token_window(path, fingerprint, start, end, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, fingerprint=np.array(fingerprint), start=np.array(start),
                            end=np.array(end), hidden=values)
    os.replace(temporary, path)


def load_token_window(path, fingerprint, start, end, expected_rows, dimension):
    with np.load(path, allow_pickle=False) as saved:
        if str(saved['fingerprint']) != fingerprint or int(saved['start']) != start or int(saved['end']) != end:
            raise ValueError('Incompatible token-window cache')
        values = saved['hidden'].copy()
    if values.shape != (expected_rows, dimension) or not np.isfinite(values).all():
        raise ValueError('Invalid token-window cache')
    return values


def encode_document(doc, rows, encoder, context_tokens, overlap, output, fingerprint, resume_roots, deadline):
    inputs, annotations, source_spans = encoder.prepare(doc['text'], rows)
    total = len(inputs['input_ids'])
    windows = macro_windows(total, context_tokens, overlap)
    retained = []
    doc_key = sha(rows[0]['document_id'].encode())[:24]
    cache = output/'checkpoints/token_windows'/doc_key
    for number, (start, end) in enumerate(windows):
        skip = overlap if start > 0 else 0
        expected_rows = max(0, end-start-skip)
        stamp = sha(canonical([fingerprint, doc_key, number, start, end]).encode())
        path = cache/f'{number:06d}.npz'
        candidates = [path] if path.exists() else []
        for previous in resume_roots:
            candidates.extend(Path(previous).glob(f'**/{fingerprint[:16]}/checkpoints/token_windows/{doc_key}/{path.name}'))
        if candidates:
            values = load_token_window(candidates[0], stamp, start, end, expected_rows, encoder.dimension)
        else:
            if time.perf_counter() >= deadline:
                return None
            sliced = {key: value[start:end] for key, value in inputs.items()}
            # Instructions/CLS occur only in the first macro; SEP only in the last.
            values = encoder.embed_encoded(sliced)[skip:]
            if values.shape != (expected_rows, encoder.dimension) or not np.isfinite(values).all():
                raise ValueError('Wrong token representation shape')
        save_token_window(path, stamp, start, end, values)
        retained.append(values)
        print(f'  macro {number+1}/{len(windows)}: tokens {start}:{end} saved', flush=True)
    combined = np.concatenate(retained, axis=0)
    if combined.shape != (total, encoder.dimension):
        raise ValueError('Long late chunking failed to reconstruct one state per input token')
    # Pool only AFTER the ordered token states have been reconstructed. A chunk
    # may cross a macro boundary, exactly as in upstream _embed_with_overlap.
    vectors = encoder.pool(combined, annotations)
    provenance = []
    for (a,b), (source_a,source_b) in zip(annotations, source_spans):
        provenance.append({'pooling_token_start':a, 'pooling_token_end':b,
                           'document_token_start':source_a, 'document_token_end':source_b,
                           'macro_windows':[i for i,(x,y) in enumerate(windows)
                                            if max(a,x+(overlap if x>0 else 0)) < min(b,y)]})
    return vectors, provenance, windows, list(cache.glob('*.npz'))


def normalize_vectors(vectors, dimension):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != dimension or not np.isfinite(vectors).all():
        raise ValueError('Invalid vector shape or non-finite values')
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms <= 1e-8).any():
        raise ValueError('Zero vector')
    return vectors / norms


def save_checkpoint(path, fingerprint, indices, vectors, provenance, elapsed):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, fingerprint=np.array(fingerprint),
                            indices=np.asarray(indices, dtype=np.int64), vectors=np.asarray(vectors, dtype=np.float32),
                            provenance=np.array(canonical(provenance)), elapsed=np.array(elapsed))
    os.replace(temp, path)


def load_checkpoint(path, fingerprint, allowed, dimension):
    with np.load(path, allow_pickle=False) as saved:
        if str(saved['fingerprint']) != fingerprint:
            raise ValueError(f'Incompatible checkpoint: {path}')
        indices = saved['indices'].tolist()
        vectors = saved['vectors'].copy()
        provenance = json.loads(str(saved['provenance']))
        elapsed = float(saved['elapsed'])
    if len(indices) != len(set(indices)) or not set(indices).issubset(allowed):
        raise ValueError('Invalid checkpoint chunk indices')
    if len(vectors) != len(indices) or len(provenance) != len(indices):
        raise ValueError('Incomplete checkpoint arrays')
    checked = normalize_vectors(vectors, dimension)
    if not np.allclose(checked, vectors, atol=1e-5):
        raise ValueError('Checkpoint vectors are not normalized')
    return indices, vectors.tolist(), provenance, elapsed


class JinaEncoder:
    dimension = 1024

    def __init__(self, allow_cpu=False):
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if self.device == 'cpu' and not allow_cpu:
            raise RuntimeError('Enable a Kaggle GPU accelerator and rerun. CPU is disabled by default.')
        self.dtype = torch.float16 if self.device == 'cuda' else torch.float32
        config = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                           code_revision=CODE_REVISION, trust_remote_code=True)
        config.use_flash_attn = False  # T4/P100 compatible: no FlashAttention compilation.
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, use_fast=True)
        if not self.tokenizer.is_fast:
            raise RuntimeError('A fast tokenizer with offset mappings is required')
        self.model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION,
                                              code_revision=CODE_REVISION, config=config,
                                              trust_remote_code=True, torch_dtype=self.dtype).to(self.device).eval()
        self.prefix_text = self.model._task_instructions[TASK]
        self.description = {'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'code_revision': CODE_REVISION,
                            'task': TASK, 'dimension': self.dimension, 'dtype': str(self.dtype),
                            'pooling': 'upstream chunked_pooling; prefix/CLS in first chunk, SEP in last; L2-normalized float32'}

    def prepare(self, text, records):
        source = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        spans = token_spans(source['offset_mapping'], records)
        instruction = self.tokenizer(self.prefix_text, add_special_tokens=False)['input_ids']
        encoded = self.tokenizer(self.prefix_text+text, add_special_tokens=True, truncation=False)
        encoded.pop('token_type_ids', None)
        # Upstream tokenizes instruction+document together. Verify cue translation
        # remains exact, rather than assume separate tokenizations are additive.
        expected = self.tokenizer.build_inputs_with_special_tokens(instruction+source['input_ids'])
        if encoded['input_ids'] != expected:
            raise ValueError('Instruction boundary changes tokenizer IDs; reference cue mapping needs review')
        annotations = _extend_special_tokens(spans, n_instruction_tokens=len(instruction),
                                              include_prefix=True, include_sep=True)
        if annotations[-1][1] != len(encoded['input_ids']):
            raise ValueError('Last chunk does not include the document SEP token')
        return dict(encoded), annotations, spans

    def embed_encoded(self, encoded):
        torch = self.torch
        if len(encoded['input_ids']) > 8192:
            raise ValueError('Context exceeds 8192 tokens; refusing truncation')
        inputs = {k: torch.tensor([v], device=self.device) for k,v in encoded.items()}
        adapter = torch.full((1,), self.model._adaptation_map[TASK], dtype=torch.int32, device=self.device)
        try:
            with torch.inference_mode():
                return self.model(**inputs, adapter_mask=adapter)[0][0].detach().cpu().numpy()
        except torch.cuda.OutOfMemoryError as error:
            raise RuntimeError('GPU out of memory. Set CONTEXT_TOKENS=4096 (or 2048) and start a new run. Window sizes are never silently changed.') from error

    def pool(self, hidden, annotations):
        # Exact upstream sum/divide/cast ordering, on the reassembled CPU tensor.
        tensor = self.torch.from_numpy(hidden).unsqueeze(0)
        vectors = chunked_pooling([tensor], [annotations], max_length=None)[0]
        return normalize_vectors(np.stack(vectors), self.dimension)

    def embed_query(self, text):
        # Use Jina's official query adapter/prompt/pooling for search.
        return self.model.encode([text], task='retrieval.query', max_length=8192)[0]


def archive_outputs(output, output_root):
    archive = Path(output_root).parent / 'finroute_late_chunking_results.zip'
    temp = archive.with_suffix('.tmp')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in output.rglob('*'):
            if path.is_file() and not path.name.endswith('.tmp'):
                bundle.write(path, Path('finroute_late_chunking') / output.name / path.relative_to(output))
    os.replace(temp, archive)
    return archive


def verify_reference_model(encoder):
    """Kaggle preflight: compare actual Jina outputs to the pinned upstream code."""
    import ast
    import tempfile
    import textwrap
    import urllib.request
    from types import SimpleNamespace
    torch = encoder.torch
    namespace = {'torch': torch}
    for path, expected in REFERENCE_SOURCE_HASHES.items():
        url = f'https://raw.githubusercontent.com/jina-ai/late-chunking/{REFERENCE_REVISION}/{path}'
        source = urllib.request.urlopen(url, timeout=60).read().decode().replace('\r\n', '\n')
        if sha(source.encode()) != expected:
            raise ValueError('Upstream source checksum mismatch')
        tree = ast.parse(source)
        wanted = ['chunked_pooling'] if path.endswith('__init__.py') else ['_extend_special_tokens', '_embed_with_overlap']
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                code = textwrap.dedent('\n'.join(source.splitlines()[node.lineno-1:node.end_lineno]))
                exec(compile(code, url, 'exec'), namespace)
    class ReferenceModel:
        device = encoder.model.device
        def __call__(self, **inputs):
            adapter = torch.full((1,), encoder.model._adaptation_map[TASK], dtype=torch.int32, device=self.device)
            with torch.inference_mode():
                return encoder.model(**inputs, adapter_mask=adapter)
    text = ('Berlin is the capital of Germany. Its residents need banking services. '
            'تحتفظ البنوك بالسجلات الأصلية. ويجب حماية حقوق العملاء. ')*4
    boundary = text.index('Its')
    rows = [{'document_id':'reference-check','chunk_id':str(i),'metadata':{'char_start':a,'char_end':b}}
            for i,(a,b) in enumerate([(0,boundary),(boundary,len(text))])]
    inputs, annotations, source_spans = encoder.prepare(text, rows)
    instruction_length = len(encoder.tokenizer(encoder.prefix_text, add_special_tokens=False)['input_ids'])
    assert annotations == namespace['_extend_special_tokens'](source_spans, instruction_length)
    results = []
    for length, overlap in [(8192,256),(128,32)]:
        settings = SimpleNamespace(long_late_chunking_embed_size=length, long_late_chunking_overlap_size=overlap)
        tensors = {key:torch.tensor([value],device=encoder.model.device) for key,value in inputs.items()}
        hidden = namespace['_embed_with_overlap'](settings,ReferenceModel(),tensors)
        expected = namespace['chunked_pooling']([hidden],[annotations],max_length=None)[0]
        expected = normalize_vectors(np.stack(expected),encoder.dimension)
        with tempfile.TemporaryDirectory() as temp:
            actual, _, _, _ = encode_document({'text':text},rows,encoder,length,overlap,
                                               Path(temp),'v'*64,[],float('inf'))
        # FP16 CPU-vs-GPU reductions may differ slightly; the token-level
        # arithmetic and selection are identical, not necessarily every bit.
        cosine = np.sum(expected*actual,axis=1)
        difference = float(np.max(np.abs(expected-actual)))
        if not np.allclose(expected,actual,atol=3e-4,rtol=3e-3) or cosine.min() < .99999:
            raise ValueError(f'Reference numerical parity failed: cosine={cosine.min()}, max_abs={difference}')
        results.append({'context_tokens':length,'overlap_tokens':overlap,
                        'minimum_cosine':float(cosine.min()),'maximum_absolute_difference':difference})
    return {'status':'passed','reference_revision':REFERENCE_REVISION,'cases':results,
            'scope':'Actual loaded Jina weights, joint prompt tokenization, reference first/last token policy, normal and long late chunking; numerical tolerance, not bitwise GPU identity.'}


@register("chunker", "late_chunking")
def run_pipeline(data_root, baseline_path, output_root, encoder, context_tokens=8192, resume_roots=(), max_seconds=8*3600, macro_overlap=256):
    run_started = time.perf_counter()
    if not 1024 <= context_tokens <= 8192:
        raise ValueError('CONTEXT_TOKENS must be between 1024 and 8192, including prompt/special tokens')
    records, documents, input_hashes = load_inputs(data_root, baseline_path)
    config = {'format_version': 2, **encoder.description, 'context_tokens': context_tokens,
              'macro_overlap': macro_overlap, 'window_policy': 'paper Algorithm 2 / upstream sequential macro windows; discard repeated left-overlap states and pool after concatenation',
              'inputs': input_hashes}
    fingerprint = sha(canonical(config).encode())
    output = Path(output_root) / fingerprint[:16]
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'run_config.json', {'fingerprint': fingerprint, **config})
    dimension = encoder.dimension
    full_vectors = np.empty((len(records), dimension), dtype=np.float32)
    all_provenance, doc_reports = {}, []
    for doc_number, (doc_id, doc) in enumerate(documents.items(), 1):
        started = time.perf_counter()
        indices = doc['indices']
        filename = sha(doc_id.encode())[:24] + '.npz'
        checkpoint = output / 'checkpoints' / filename
        candidates = ([checkpoint] if checkpoint.exists() else [])
        for resume_root in resume_roots:
            candidates.extend(Path(resume_root).glob(f'**/{fingerprint[:16]}/checkpoints/{filename}'))
        completed, vectors, provenance, prior_time = [], [], [], 0.0
        for candidate in candidates:
            saved = load_checkpoint(candidate, fingerprint, set(indices), dimension)
            if len(saved[0]) > len(completed):
                completed, vectors, provenance, prior_time = saved
        resumed_count = len(completed)
        if completed:
            save_checkpoint(checkpoint, fingerprint, completed, vectors, provenance, prior_time)
        already_done = set(completed)
        if len(already_done) != len(indices):
            result = encode_document(doc, [records[i] for i in indices], encoder,
                                     context_tokens, macro_overlap, output, fingerprint,
                                     resume_roots, run_started+max_seconds)
            if result is None:
                report = {'status':'partial', 'reason':'Graceful time limit; save this version and attach its outputs to resume.',
                          'fingerprint':fingerprint, 'completed_chunks':len(all_provenance),
                          'total_chunks':len(records), 'total_documents':len(documents)}
                atomic_json(output/'manifest.json',report)
                return output, archive_outputs(output,output_root), report
            pooled, provenance, windows, cache_files = result
            completed = list(indices)
            vectors = normalize_vectors(pooled,dimension).tolist()
            save_checkpoint(checkpoint,fingerprint,completed,vectors,provenance,
                            prior_time+time.perf_counter()-started)
            # Only our generated intermediate caches are removed, after the
            # compact document checkpoint has been atomically committed.
            for cache_file in cache_files:
                cache_file.unlink()
        # Copy imported complete checkpoints into this run's persistent output too.
        save_checkpoint(checkpoint, fingerprint, completed, vectors, provenance,
                        prior_time + time.perf_counter()-started)
        for index, vector, info in zip(completed, vectors, provenance):
            full_vectors[index] = vector
            all_provenance[index] = info
        doc_reports.append({'document_id': doc_id, 'source': doc['source'], 'chunks': len(indices),
                            'resumed_chunks': resumed_count,
                            'processing_seconds_including_prior_sessions': prior_time + time.perf_counter()-started})
        print(f'[{doc_number}/{len(documents)}] {doc["source"]}: {len(completed)}/{len(indices)} chunks saved', flush=True)
        atomic_json(output / 'progress.json', {'fingerprint': fingerprint, 'completed_documents': doc_number,
                                              'total_documents': len(documents), 'completed_chunks': len(all_provenance),
                                              'total_chunks': len(records)})
    normalize_vectors(full_vectors, dimension)
    if len(all_provenance) != len(records):
        raise ValueError('Missing output chunks')
    np.save(output / 'embeddings.npy', full_vectors, allow_pickle=False)
    with (output / 'chunks.jsonl').open('w', encoding='utf-8') as stream:
        for index, record in enumerate(records):
            stream.write(json.dumps({**record, 'late_chunking': {'embedding_row': index, **all_provenance[index]}}, ensure_ascii=False) + '\n')
    report = {'status': 'complete', 'fingerprint': fingerprint, 'documents': len(documents),
              'chunks': len(records), 'vector_dimension': dimension, 'source_inputs_unchanged': True,
              'original_chunk_fields_preserved': True, 'vectors_finite': True,
              'vectors_l2_normalized': bool(np.allclose(np.linalg.norm(full_vectors, axis=1), 1, atol=1e-5)),
              'documents_report': doc_reports}
    # Re-read saved artifacts before declaring success.
    saved_vectors = np.load(output / 'embeddings.npy', allow_pickle=False)
    saved_records = [json.loads(line) for line in (output / 'chunks.jsonl').read_text(encoding='utf-8').splitlines()]
    if not np.array_equal(full_vectors, saved_vectors) or len(saved_records) != len(records):
        raise ValueError('Saved output verification failed')
    for original, saved in zip(records, saved_records):
        if any(saved[key] != value for key, value in original.items()):
            raise ValueError('Original chunk record changed')
    _, _, after_hashes = load_inputs(data_root, baseline_path)
    if after_hashes != input_hashes:
        raise ValueError('Input files changed during the run')
    atomic_json(output / 'manifest.json', report)
    (output / 'README.txt').write_text(
        'embeddings.npy: float32 matrix, one row per chunks.jsonl line, in original baseline order.\n'
        'chunks.jsonl: unchanged original fields plus late_chunking provenance and embedding_row.\n'
        'checkpoints/: safe non-pickle NPZ checkpoints for continuing this exact run.\n'
        'Use jinaai/jina-embeddings-v3 with the pinned revisions in run_config.json and task retrieval.query for search.\n'
        'Source model license: https://huggingface.co/jinaai/jina-embeddings-v3 (CC-BY-NC-4.0).\n', encoding='utf-8')
    return output, archive_outputs(output, output_root), report
