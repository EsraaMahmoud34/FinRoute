"""Offline comparison of chunkers on the frozen baseline's normalized documents."""
from __future__ import annotations

import copy
import json
import re
from bisect import bisect_left

import sentencepiece as spm
from langchain_text_splitters import RecursiveCharacterTextSplitter

from finroute.chunking import master
from finroute.chunking.chunking import digest, language, load_document, resolve_source_path
from finroute.core.registry import register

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


@register("chunker", "recursive")
def recursive_chunks(doc, tokenizer):
    return make_records(doc, 'recursive', recursive_ranges, tokenizer)


@register("chunker", "sentence")
def sentence_chunks(doc, tokenizer):
    return make_records(doc, 'sentence', sentence_ranges, tokenizer)


@register("chunker", "fixed_character")
def fixed_character_chunks(doc, tokenizer):
    return make_records(doc, 'fixed_character', fixed_character_ranges, tokenizer)


