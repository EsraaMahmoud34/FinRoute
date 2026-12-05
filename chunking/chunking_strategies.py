"""Offline comparison of chunkers on the frozen baseline's normalized documents."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import statistics
import sys
from bisect import bisect_left
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import sentencepiece as spm
from langchain_text_splitters import RecursiveCharacterTextSplitter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chunking import master
from chunking.chunking import digest, language, load_document, resolve_source_path

ROOT = Path(__file__).resolve().parents[1]
TOKEN_LIMIT = 512
OVERLAP = 64
SEPARATORS = ['\n\n', '\n', '. ', '؟ ', '? ', '! ', '؛ ', '; ', '، ', ', ', ' ', '']
SENTENCE_END = re.compile(r'''[.!?؟]+["'”’»\)\]]*(?=\s|$)''')
ABBREVIATION = re.compile(r'\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|No|Art|Sec|e\.g|i\.e)\.$', re.I)


class BGETokenizer:
    name = 'bge-m3-sentencepiece-local'

    def __init__(self, model):
        self.processor = spm.SentencePieceProcessor(model_file=str(model))

    def encode(self, text, **kwargs):
        return self.processor.encode(text, out_type=int, add_bos=False, add_eos=False)

    def count(self, text):
        return len(self.encode(text))

    def boundaries(self, text):
        # SentencePiece proto offsets are UTF-8 byte offsets, not Python characters.
        byte_offsets = [0]
        for character in text:
            byte_offsets.append(byte_offsets[-1] + len(character.encode('utf-8')))
        proto = self.processor.encode(text, return_type='proto', add_bos=False, add_eos=False)
        return [(bisect_left(byte_offsets, piece.begin), bisect_left(byte_offsets, piece.end))
                for piece in proto.pieces]

    def overlap_start(self, text, start, end, target=OVERLAP):
        pieces = self.boundaries(text[start:end])
        for a, _ in pieces[max(0, len(pieces) - target):]:
            candidate = start + a
            if candidate > start and self.count(text[candidate:end]) <= target:
                return candidate
        return end


def token_windows(text, start, end, tokenizer):
    """Split an oversized unit at token boundaries without decoding/replacing text."""
    while start < end:
        remaining = text[start:end]
        pieces = tokenizer.boundaries(remaining)
        if len(pieces) <= TOKEN_LIMIT:
            yield start, end
            break
        candidates = sorted({start + b for _, b in pieces[:TOKEN_LIMIT] if b > 0}, reverse=True)
        stop = next((b for b in candidates if tokenizer.count(text[start:b]) <= TOKEN_LIMIT), None)
        if stop is None:
            raise ValueError('Cannot fit a source character in the token limit')
        yield start, stop
        if stop == end:
            break
        start = tokenizer.overlap_start(text, start, stop)


def recursive_ranges(text, tokenizer):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=TOKEN_LIMIT, chunk_overlap=OVERLAP, length_function=tokenizer.count,
        separators=SEPARATORS, keep_separator='end', strip_whitespace=False,
    )
    previous_start, previous_end = -1, 0
    parts = splitter.split_text(text)
    remaining_characters = sum(map(len, parts))
    for part in parts:
        remaining_characters -= len(part)
        # Do not use LangChain add_start_index: it subtracts token overlap as characters.
        minimum = (tokenizer.overlap_start(text, previous_start, previous_end)
                   if previous_start >= 0 else 0)
        while minimum > previous_start + 1 and text[minimum-1:minimum].isspace():
            minimum -= 1
        # Repeated passages can match at many offsets. Leave enough remaining
        # chunk characters to cover the document, including its final tail.
        minimum = max(minimum, previous_start + 1, previous_end - len(part) + 1,
                      len(text) - remaining_characters - len(part))
        start = text.find(part, minimum)
        if start < 0 or text[previous_end:start].strip():
            raise ValueError('Cannot align recursive chunk to its exact source span')
        end = start + len(part)
        # BPE token lengths are not additive; recheck LangChain's merged passages.
        if tokenizer.count(part) > TOKEN_LIMIT:
            yield from token_windows(text, start, end, tokenizer)
        else:
            yield start, end
        previous_start, previous_end = start, end


def sentence_spans(text):
    start = 0
    for match in SENTENCE_END.finditer(text):
        if text[match.start()] == '.' and ABBREVIATION.search(text[:match.end()]):
            continue
        end = match.end()
        while end < len(text) and text[end].isspace():
            end += 1
        yield start, end
        start = end
    if start < len(text):
        yield start, len(text)


def sentence_ranges(text, tokenizer):
    units = []
    for start, end in sentence_spans(text):
        if tokenizer.count(text[start:end]) > TOKEN_LIMIT:
            units.extend(token_windows(text, start, end, tokenizer))
        else:
            units.append((start, end))
    i = 0
    while i < len(units):
        start, end = units[i]
        j = i + 1
        while j < len(units) and tokenizer.count(text[start:units[j][1]]) <= TOKEN_LIMIT:
            end = units[j][1]
            j += 1
        yield start, end
        if j == len(units):
            break
        # Repeat as many complete trailing sentences as fit within the target.
        # If no complete sentence fits, use no extra overlap rather than cut it.
        next_i = j
        for k in range(j - 1, i, -1):
            if tokenizer.count(text[units[k][0]:end]) > OVERLAP:
                break
            if tokenizer.count(text[units[k][0]:units[j][1]]) > TOKEN_LIMIT:
                break
            next_i = k
        i = next_i


def fixed_character_ranges(text, tokenizer=None):
    start = 0
    while start < len(text):
        end = min(start + 2048, len(text))
        yield start, end
        if end == len(text):
            break
        start += 2048 - 256


def make_records(doc, strategy, ranges, tokenizer):
    spans = master.units(doc)
    records = []
    for start, end in ranges(doc.content, tokenizer):
        text = doc.content[start:end]
        if not text.strip():
            continue
        touched = [span for span in spans if span['start'] < end and span['end'] > start]
        hierarchy = copy.deepcopy(touched[0]['hierarchy']) if touched else []
        metadata = copy.deepcopy(doc.metadata)
        config = {'method': strategy, 'tokenizer': tokenizer.name,
                  'target_chunk_size': 2048 if strategy == 'fixed_character' else TOKEN_LIMIT,
                  'target_overlap': 256 if strategy == 'fixed_character' else OVERLAP,
                  'length_unit': 'characters' if strategy == 'fixed_character' else 'tokens'}
        metadata.update(char_start=start, char_end=end,
                        page_numbers=sorted({s['page_no'] for s in touched}),
                        section_hierarchy=hierarchy,
                        article_numbers=[p['title'] for p in hierarchy if p['level'] == 3],
                        ingestion_blocks=copy.deepcopy(touched),
                        token_count=tokenizer.count(text), chunking=config)
        records.append({'document_id': doc.document_id,
                        'chunk_id': f'{doc.document_id}:{strategy}:{start:08d}-{end:08d}:{digest(text)[:12]}',
                        'language': language(text), 'original_text': text, 'metadata': metadata})
    return records


def validate_records(records, documents, tokenizer, strategy, all_ids):
    grouped = defaultdict(list)
    overlaps = []
    for record in records:
        if set(record) != {'document_id', 'chunk_id', 'language', 'original_text', 'metadata'}:
            raise ValueError('Baseline JSONL schema mismatch')
        if record['chunk_id'] in all_ids:
            raise ValueError('Duplicate chunk ID across strategies')
        all_ids.add(record['chunk_id'])
        doc = documents[record['document_id']]
        meta = record['metadata']
        a, b = meta['char_start'], meta['char_end']
        assert 0 <= a < b <= len(doc.content)
        assert record['original_text'] == doc.content[a:b]
        assert record['language'] in {'ar', 'en'}
        assert meta['token_count'] == tokenizer.count(record['original_text'])
        if strategy != 'fixed_character':
            assert meta['token_count'] <= TOKEN_LIMIT
        for key, value in doc.metadata.items():
            assert meta[key] == value, f'Source metadata changed: {key}'
        touched = [s for s in doc.spans if s['start'] < b and s['end'] > a]
        assert meta['page_numbers'] == sorted({s['page_no'] for s in touched})
        grouped[doc.document_id].append(record)
    assert set(grouped) == set(documents)
    for key, rows in grouped.items():
        text = documents[key].content
        covered = bytearray(len(text))
        last_start, last_end = -1, 0
        for row in rows:
            a, b = row['metadata']['char_start'], row['metadata']['char_end']
            assert a > last_start and b > last_end
            assert not text[last_end:a].strip()
            overlap = text[a:last_end] if a < last_end else ''
            overlaps.append(tokenizer.count(overlap))
            covered[a:b] = b'\1' * (b-a)
            if strategy == 'fixed_character':
                assert b == min(a + 2048, len(text))
                assert a == (0 if last_start < 0 else last_start + 1792)
            last_start, last_end = a, b
        assert all(value or char.isspace() for value, char in zip(covered, text))
    return {'documents': len(grouped), 'exact_source_offsets': True,
            'source_metadata_preserved': True, 'full_nonwhitespace_coverage': True,
            'token_counts_recomputed': True, 'ids_unique_across_strategies': True,
            'minimum_overlap_tokens': min(overlaps), 'maximum_overlap_tokens': max(overlaps)}


def summarize(records, seconds):
    counts = [r['metadata']['token_count'] for r in records]
    return {'chunks': len(records), 'average_tokens': statistics.mean(counts),
            'minimum_tokens': min(counts), 'maximum_tokens': max(counts),
            'stddev_tokens': statistics.pstdev(counts), 'processing_seconds': seconds}


def run(root=ROOT, model=Path('C:/external/bge-m3-tokenizer/sentencepiece.bpe.model')):
    folder = root / 'contextual retrieval/chunked'
    preserved = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file()}
    baseline = [json.loads(line) for line in (folder / 'dataset_a.baseline.jsonl').read_text(encoding='utf-8').splitlines()]
    tokenizer = BGETokenizer(model)
    sources = dict.fromkeys(row['metadata']['source'] for row in baseline)
    documents = {}
    source_hashes = {}
    for source in sources:
        path = resolve_source_path(root, source)
        source_hashes[source] = hashlib.sha256(path.read_bytes()).hexdigest()
        doc = load_document(root / source, root)
        assert doc is not None and doc.document_id not in documents
        documents[doc.document_id] = doc
    manifest = json.loads((root / 'contextual retrieval/reports/active_input_manifest.json').read_text(encoding='utf-8'))
    assert source_hashes == {e['source'].replace('\\', '/'): e['sha256'] for e in manifest['included']}
    report = {'documents': len(documents), 'tokenizer': tokenizer.name,
              'tokenizer_sha256': hashlib.sha256(model.read_bytes()).hexdigest(),
              'versions': {name: version(name) for name in ['sentencepiece', 'langchain-text-splitters']},
              'normalized_source_sha256': {key: digest(doc.content) for key, doc in documents.items()},
              'timing_scope': 'Wall-clock splitting, token counts, IDs and metadata construction; excludes imports, shared source loading, validation and JSONL I/O. Structure-aware is an in-memory rerun, not its original historical runtime.',
              'stddev_definition': 'population standard deviation',
              'sentence_overlap_policy': 'Longest complete-sentence suffix up to 64 tokens; zero when no complete suffix fits. Oversized sentences use token-boundary windows with up to 64 tokens of overlap.',
              'recursive_reference': 'https://reference.langchain.com/python/langchain-text-splitters/character/RecursiveCharacterTextSplitter',
              'strategies': {}}
    all_ids = set()
    master.ENC = tokenizer
    master.count.cache_clear()
    started = perf_counter()
    replay = [row for doc in documents.values() for row in master.chunk(doc, TOKEN_LIMIT, OVERLAP)]
    elapsed = perf_counter() - started
    assert replay == baseline, 'Recomputed structure-aware baseline differs; existing files were not touched'
    entry = summarize(baseline, elapsed)
    entry['validation'] = validate_records(baseline, documents, tokenizer, 'structure_aware', all_ids)
    entry['file'] = 'dataset_a.baseline.jsonl'
    report['strategies']['structure_aware'] = entry
    generated = {}
    for name, ranges in [('recursive', recursive_ranges), ('sentence', sentence_ranges),
                         ('fixed_character', fixed_character_ranges)]:
        started = perf_counter()
        rows = [row for doc in documents.values() for row in make_records(doc, name, ranges, tokenizer)]
        elapsed = perf_counter() - started
        entry = summarize(rows, elapsed)
        entry['validation'] = validate_records(rows, documents, tokenizer, name, all_ids)
        entry['file'] = f'dataset_{name}.baseline.jsonl'
        report['strategies'][name] = entry
        generated[folder / entry['file']] = rows
        print(f'{name}: {len(rows)} chunks; {elapsed:.3f}s', flush=True)
    for source, expected in source_hashes.items():
        assert hashlib.sha256(resolve_source_path(root, source).read_bytes()).hexdigest() == expected
    for path, expected in preserved.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    report['existing_files_unchanged'] = {p.name: value for p, value in preserved.items()}
    for path in [*generated, folder / 'comparison_report.json']:
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite existing output: {path}')
    for path, rows in generated.items():
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        assert [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] == rows
    (folder / 'comparison_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(report['strategies'], indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer-model', type=Path, default=Path('C:/external/bge-m3-tokenizer/sentencepiece.bpe.model'))
    args = parser.parse_args()
    run(model=args.tokenizer_model)
