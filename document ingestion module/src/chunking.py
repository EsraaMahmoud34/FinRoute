"""Shared, deterministic original chunks for all FinRoute experiments."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path


def digest(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def language(text: str, fallback: str = 'en') -> str:
    text = re.sub(r'<[^>]*>', '', text)
    ar = len(re.findall(r'[\u0621-\u064a]', text))
    en = len(re.findall(r'[A-Za-z]', text))
    return ('ar' if ar >= en else 'en') if ar + en else (fallback if fallback in {'ar', 'en'} else 'en')


def block_text(block: dict) -> str:
    if isinstance(block.get('text'), str):
        return block['text']
    if 'table' in block:
        return block['table'].get('html', '')
    if 'figure' in block:
        return json.dumps(block['figure'], ensure_ascii=False, sort_keys=True)
    return block.get('latex') or ''


@dataclass
class Document:
    document_id: str
    content: str
    metadata: dict
    spans: list[dict]

    @property
    def sections(self) -> list[tuple[int, int]]:
        starts = sorted({0, *(s['start'] for s in self.spans if s['block'].get('type') == 'heading')})
        return list(zip(starts, starts[1:] + [len(self.content)]))


def resolve_source_path(root: Path, source: str) -> Path:
    path = root / Path(source.replace('\\', '/'))
    mapping = root / 'data/source_paths.json'
    if not path.exists() and mapping.is_file():
        sources = json.loads(mapping.read_text(encoding='utf-8'))
        path = root / sources.get(source.replace('\\', '/'), source)
    return path


def load_document(path: Path, root: Path) -> Document | None:
    data = json.loads(resolve_source_path(root, path.relative_to(root).as_posix()).read_text(encoding='utf-8-sig'))
    if '$schema' in data or '$defs' in data:
        return None
    if not isinstance(data.get('pages'), list) or not isinstance(data.get('document'), dict):
        raise ValueError(f'Expected a parsed FinRoute document: {path.name}')
    from jsonschema import Draft202012Validator
    schema_path = Path(__file__).resolve().parent.parent/'schemas'/'chunk_input.schema.json'
    validator = Draft202012Validator(json.loads(schema_path.read_text(encoding='utf-8')))
    errors = [error.message for error in validator.iter_errors(data)]
    if errors:
        raise ValueError(f'{path.name}: schema validation failed: {errors[0]}')
    relative = path.relative_to(root).as_posix()
    metadata = copy.deepcopy({key: value for key, value in data.items() if key != 'pages'})
    metadata['ingestion_metadata'] = copy.deepcopy(metadata)
    metadata['ingestion_pages'] = [copy.deepcopy({k: v for k, v in page.items() if k != 'blocks'}) for page in data['pages']]
    metadata['non_text_blocks'] = []
    metadata['source'] = relative
    parts, spans, cursor, section = [], [], 0, ''
    for page in data['pages']:
        for index, block in enumerate(page['blocks']):
            text = block_text(block)
            if not text:
                metadata['non_text_blocks'].append({'page_no': page['page_no'], 'block_index': index, 'block': copy.deepcopy(block)})
                continue
            if parts:
                cursor += 2
            if block['type'] == 'heading':
                section = text
            spans.append({'start': cursor, 'end': cursor+len(text), 'section': section,
                          'page_no': page['page_no'], 'block_index': index,
                          'page_metadata': copy.deepcopy({k: v for k, v in page.items() if k != 'blocks'}),
                          'block': copy.deepcopy(block)})
            parts.append(text)
            cursor += len(text)
    content = '\n\n'.join(parts)
    if not content.strip():
        raise ValueError(f'Parsed document contains no content: {path.name}')
    return Document(data['document'].get('doc_id') or digest(relative)[:20], content, metadata, spans)


def make_chunks(doc: Document, size: int = 1400, overlap: int = 200) -> list[dict]:
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError('chunk_size must be positive and 0 <= overlap < chunk_size')
    chunks, start = [], 0
    while start < len(doc.content):
        end = min(start+size, len(doc.content))
        if end < len(doc.content):
            floor = start + size//2
            for boundary in ('\n\n', '\n', ' '):
                candidate = doc.content.rfind(boundary, floor, end)
                if candidate >= floor:
                    end = candidate + len(boundary)
                    break
        text = doc.content[start:end]
        spans = [s for s in doc.spans if s['start'] < end and s['end'] > start]
        meta = copy.deepcopy(doc.metadata)
        meta.update(document_title=doc.metadata['document'].get('title', ''),
                    page_numbers=sorted({s['page_no'] for s in spans}),
                    section=spans[0]['section'] if spans else '', char_start=start, char_end=end,
                    ingestion_blocks=copy.deepcopy(spans),
                    chunking={'algorithm': 'characters-v1', 'size': size, 'overlap': overlap})
        chunks.append({'document_id': doc.document_id,
                       'chunk_id': f'{doc.document_id}:{start:08d}-{end:08d}:{digest(text)[:12]}',
                       'language': language(text, doc.metadata['document'].get('language', 'en')),
                       'original_text': text, 'metadata': meta})
        if end == len(doc.content):
            break
        next_start = max(start+1, end-overlap)
        if overlap and next_start > 0 and not doc.content[next_start-1].isspace():
            boundary = max(doc.content.rfind(separator, start+1, next_start) for separator in (' ', '\n', '\t'))
            if boundary > start:
                next_start = boundary+1
        start = next_start
    return chunks


def existing_chunks(path: Path, documents: list[Document]) -> dict[str, list[dict]]:
    """Import a frozen baseline without rewriting IDs, boundaries, or metadata."""
    docs = {doc.document_id: doc for doc in documents}
    groups = {doc.document_id: [] for doc in documents}
    seen = set()
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ('document_id', 'chunk_id', 'language', 'original_text', 'metadata'):
            if key not in row:
                raise ValueError(f'Baseline line {number}: missing {key}')
        if row['document_id'] not in docs:
            continue
        identity = (row['document_id'], row['chunk_id'])
        if identity in seen:
            raise ValueError(f'Duplicate baseline chunk ID at line {number}')
        seen.add(identity)
        if not isinstance(row['original_text'], str) or not row['original_text'] or row['original_text'] not in docs[row['document_id']].content:
            raise ValueError(f'Baseline line {number}: original text does not occur verbatim in source')
        if not isinstance(row['metadata'], dict) or row['language'] not in {'ar', 'en'}:
            raise ValueError(f'Baseline line {number}: invalid metadata or language')
        groups[row['document_id']].append(copy.deepcopy(row))
    for doc in documents:
        if not groups[doc.document_id]:
            raise ValueError(f'No baseline chunks for document {doc.document_id}')
    return groups
