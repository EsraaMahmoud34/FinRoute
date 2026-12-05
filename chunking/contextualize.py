"""Embedding-independent contextual enrichment, adapted from Anthropic's cookbook."""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chunking.chunking import Document, digest, existing_chunks, language, load_document, make_chunks
from chunking.context_checkpoint import Checkpoint, process_lock
from chunking.context_providers import APIError, Provider, SYSTEM, UncertainRequest

ROOT = Path(__file__).resolve().parent
NUMBER = re.compile(r'\d+(?:[.,/٫٬]\d+)*')
DIGITS = str.maketrans('٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹', '01234567890123456789')


def load_config(path: Path) -> dict:
    path = path.resolve()
    supplied = json.loads(path.read_text(encoding='utf-8-sig'))
    config = load_config(path.parent/supplied['extends']) if 'extends' in supplied else {}
    config.update({key: value for key, value in supplied.items() if key != 'extends'})
    for key in ('input_dir', 'output_dir', 'checkpoint', 'prompt_file'):
        if key in supplied:
            config[key] = str((path.parent/supplied[key]).resolve())
    return validate_config(config)


def validate_config(config: dict) -> dict:
    if config.get('provider') not in {'anthropic', 'gemini'}:
        raise ValueError('provider must be anthropic or gemini')
    for key in ('chunk_size', 'max_context_words', 'max_output_tokens', 'context_window', 'concurrency', 'cache_ttl_seconds'):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if config['timeout_seconds'] <= 0 or config['retry_base_seconds'] < 0:
        raise ValueError('Invalid timeout or retry delay')
    if type(config['retries']) is not int or config['retries'] < 0 or type(config['chunk_overlap']) is not int or not 0 <= config['chunk_overlap'] < config['chunk_size']:
        raise ValueError('Invalid retries or chunk_overlap')
    if config['provider'] == 'anthropic' and config['cache_ttl_seconds'] not in {300, 3600}:
        raise ValueError('Anthropic cache TTL must be 300 or 3600 seconds')
    if any(rate < 0 for rate in config['pricing_per_million'].values()):
        raise ValueError('Pricing cannot be negative')
    for key in ('max_documents', 'max_chunks_per_document'):
        if config.get(key) is not None and (type(config[key]) is not int or config[key] < 0):
            raise ValueError(f'{key} must be a nonnegative integer or null')
    return config


def source_prefix(doc: Document, start: int = 0, end: int | None = None) -> str:
    end = len(doc.content) if end is None else end
    note = '' if start == 0 and end == len(doc.content) else (
        f'\nSECTION-BASED FALLBACK: only source characters {start}:{end} of {len(doc.content)} '
        'are supplied. Do not claim facts outside this section/window.\n')
    metadata = json.dumps(doc.metadata, ensure_ascii=False, sort_keys=True)
    return f'<document_metadata>\n{metadata}\n</document_metadata>\n{note}<document>\n{doc.content[start:end]}\n</document>'


def atomic_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write('\n')
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def atomic_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False)+'\n')
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


class Enricher:
    def __init__(self, config: dict, checkpoint: Checkpoint, provider=None, *, retry_uncertain=False):
        self.config, self.store = config, checkpoint
        self.provider = provider or Provider(config)
        self.template = Path(config['prompt_file']).read_text(encoding='utf-8')
        self.retry_uncertain = retry_uncertain
        self.lock = threading.RLock()
        self.key_locks: dict[str, threading.Lock] = {}
        self.usage = {key: 0 for key in ('input', 'output', 'cache_read', 'cache_write')}
        self.stats = {'api_generations': 0, 'persistent_cache_hits': 0, 'remote_caches_created': 0,
                      'remote_cache_reuses': 0, 'implicit_cache_prefixes': 0,
                      'remote_cache_fallback_reasons': [],
                      'cache_storage_upper_bound_usd': 0.0, 'validation_errors': 0}

    def query(self, chunk: dict) -> str:
        return self.template.format(chunk_content=chunk['original_text'],
                                    language='Arabic' if chunk['language'] == 'ar' else 'English',
                                    max_context_words=self.config['max_context_words'])

    def count(self, prefix: str, query: str) -> int:
        key = digest(json.dumps([self.config['provider'], self.config['model'], SYSTEM, prefix, query]))
        count = self.store.count(key)
        if count is None:
            count = self.provider.count_tokens(prefix, query)
            self.store.count(key, count)
        return count

    def scope(self, doc: Document, chunk: dict) -> dict:
        query = self.query(chunk)
        budget = self.config['context_window']-self.config['max_output_tokens']-128
        prefix = source_prefix(doc)
        if self.count(prefix, query) <= budget:
            return {'prefix': prefix, 'type': 'full_document', 'char_start': 0, 'char_end': len(doc.content)}
        start = chunk.get('metadata', {}).get('char_start')
        end = chunk.get('metadata', {}).get('char_end')
        if not isinstance(start, int) or not isinstance(end, int) or doc.content[start:end] != chunk['original_text']:
            matches = [m.start() for m in re.finditer(re.escape(chunk['original_text']), doc.content)]
            if len(matches) != 1:
                raise ValueError('An oversized-document baseline chunk with repeated text needs unambiguous char_start/char_end metadata')
            start, end = matches[0], matches[0]+len(chunk['original_text'])
        sections = [(a, b) for a, b in doc.sections if a < end and b > start]
        a, b = min(s[0] for s in sections), max(s[1] for s in sections)
        prefix = source_prefix(doc, a, b)
        if self.count(prefix, query) <= budget:
            return {'prefix': prefix, 'type': 'section', 'char_start': a, 'char_end': b}
        # A giant section is windowed at complete parsed-block boundaries. If a
        # single block is too large, the unchanged baseline chunk is the minimum.
        minimal = source_prefix(doc, start, end)
        if self.count(minimal, query) > budget:
            raise ValueError('The original chunk plus prompt exceeds the context window; nothing was truncated. Choose a larger-context model.')
        left, right = start, end
        candidates = sorted((s for s in doc.spans if a <= s['start'] < b),
                            key=lambda s: min(abs(s['start']-start), abs(s['end']-end)))
        for span in candidates:
            proposed_left, proposed_right = min(left, span['start']), max(right, span['end'])
            if self.count(source_prefix(doc, proposed_left, proposed_right), query) <= budget:
                left, right = proposed_left, proposed_right
        return {'prefix': source_prefix(doc, left, right), 'type': 'section_window',
                'char_start': left, 'char_end': right, 'section_char_start': a, 'section_char_end': b}

    def cache_for(self, prefix: str) -> str | None:
        if self.config['provider'] != 'gemini' or not self.config['explicit_cache']:
            return None
        key = 'remote:'+digest(json.dumps([self.config['provider'], self.config['model'], SYSTEM, prefix]))
        with self.lock:
            lock = self.key_locks.setdefault(key, threading.Lock())
        with lock:
            cached = self.store.remote(key)
            if cached and cached['state'] == 'inflight' and not self.retry_uncertain:
                raise UncertainRequest('A cache creation has an uncertain outcome. Resolve it before explicitly using --retry-uncertain.')
            if cached and cached['expires'] > time.time()+10:
                if cached['state'] == 'ready':
                    self.stats['remote_cache_reuses'] += 1
                    return cached['name']
                if cached['state'] == 'implicit':
                    if cached.get('name') and cached['name'] not in self.stats['remote_cache_fallback_reasons']:
                        self.stats['remote_cache_fallback_reasons'].append(cached['name'])
                    return None
            if self.count(prefix, '') < self.config['cache_min_tokens']:
                self.store.remote(key, {'state': 'implicit', 'expires': time.time()+300})
                self.stats['implicit_cache_prefixes'] += 1
                return None
            self.store.remote(key, {'state': 'inflight'})
            try:
                result = self.provider.create_cache(prefix)
            except APIError as exc:
                if exc.status in {400, 403, 404, 429}:
                    # Some model/account tiers lack explicit caching. Preserve the
                    # identical prefix, use implicit caching, and report this fact.
                    reason = str(exc)
                    self.store.remote(key, {'state': 'implicit', 'name': reason, 'expires': time.time()+300})
                    if reason not in self.stats['remote_cache_fallback_reasons']:
                        self.stats['remote_cache_fallback_reasons'].append(reason)
                    self.stats['implicit_cache_prefixes'] += 1
                    return None
                if not exc.ambiguous:
                    self.store.remote(key, {'state': 'failed'})
                raise
            self.store.remote(key, {'state': 'ready', **result})
            self.stats['remote_caches_created'] += 1
            self.stats['cache_storage_upper_bound_usd'] += result['tokens']/1_000_000*self.config['cache_ttl_seconds']/3600*self.config['pricing_per_million'].get('cache_storage_hour', 0)
            return result['name']

    def validate_context(self, context: str, chunk: dict, scope: dict, complete: bool):
        if not complete or not context.strip() or len(context.split()) > self.config['max_context_words']:
            raise ValueError('Generated context is empty, incomplete, or exceeds max_context_words; paid response retained, not regenerated')
        if language(context) != chunk['language']:
            raise ValueError('Generated context language differs from the original chunk; paid response retained')
        source_numbers = set(NUMBER.findall(scope['prefix'].translate(DIGITS)))
        new_numbers = set(NUMBER.findall(context.translate(DIGITS)))-source_numbers
        if new_numbers:
            raise ValueError('Generated context introduces a numeric reference absent from the supplied source; paid response retained')

    def enrich(self, chunk: dict, scope: dict) -> dict:
        query = self.query(chunk)
        identity = [self.config['provider'], self.config['model'], SYSTEM, scope['prefix'], query,
                    self.config['max_output_tokens'], self.config['max_context_words']]
        key = digest(json.dumps(identity, ensure_ascii=False))
        with self.lock:
            lock = self.key_locks.setdefault(key, threading.Lock())
        with lock:
            saved = self.store.request(key)
            reviewed = bool(saved and saved['state'] == 'reviewed' and saved['context'])
            if saved and saved['state'] in {'inflight', 'uncertain'} and not self.retry_uncertain:
                raise UncertainRequest('A prior generation may have been billed without a durable response. Not repeating it; inspect checkpoint before --retry-uncertain.')
            if saved and saved['response'] is not None:
                response = json.loads(saved['response'])
                with self.lock:
                    self.stats['persistent_cache_hits'] += 1
            else:
                remote = self.cache_for(scope['prefix'])
                self.store.save_request(key, 'inflight')
                try:
                    try:
                        response = self.provider.generate(scope['prefix'], query, remote)
                    except APIError as exc:
                        if not remote or exc.status not in {400, 404}:
                            raise
                        # Cache expiration is a rejected, unbilled request; retry
                        # once with the complete identical source prefix.
                        remote_key = 'remote:'+digest(json.dumps([self.config['provider'], self.config['model'], SYSTEM, scope['prefix']]))
                        self.store.remote(remote_key, {'state': 'implicit', 'name': 'Remote cache expired/rejected', 'expires': time.time()+300})
                        self.stats['remote_cache_fallback_reasons'].append('Remote cache expired/rejected')
                        response = self.provider.generate(scope['prefix'], query, None)
                except APIError as exc:
                    self.store.save_request(key, 'uncertain' if exc.ambiguous else 'failed', error=str(exc))
                    raise
                except UncertainRequest:
                    self.store.save_request(key, 'uncertain', error='Response not received; possible provider charge')
                    raise
                # Persist raw response first, including refusals/truncation, so a
                # validation or export failure can never trigger an automatic redo.
                self.store.save_request(key, 'responded', response=response)
                _, usage, _ = self.provider.unpack(response)
                self.store.save_request(key, 'responded', usage=usage)
                with self.lock:
                    self.stats['api_generations'] += 1
                    for name, value in usage.items():
                        self.usage[name] += value
            context, usage, complete = self.provider.unpack(response)
            if reviewed:
                context = saved['context']
            try:
                self.validate_context(context, chunk, scope, complete)
            except ValueError:
                self.stats['validation_errors'] += 1
                self.store.save_request(key, 'invalid', usage=usage, error='Context failed validation; response retained')
                raise
            self.store.save_request(key, 'reviewed' if reviewed else 'complete', context=context, usage=usage)
        row = copy.deepcopy(chunk)
        row.update(generated_context=context, contextualized_text=context+'\n\n'+chunk['original_text'])
        row['contextualization'] = {'provider': self.config['provider'], 'model': self.config['model'],
                                   'prompt_sha256': digest(self.template), 'request_key': key,
                                   'scope': {k: v for k, v in scope.items() if k != 'prefix'}}
        if reviewed:
            row['contextualization']['source_reviewed_language_edit'] = True
        return row

    def report(self, started: float) -> dict:
        prices = self.config['pricing_per_million']
        cost = sum(self.usage[name]*prices.get(name, 0) for name in self.usage)/1_000_000
        return {**self.stats, 'usage': self.usage,
                'estimated_generation_cost_usd': cost,
                'estimated_total_cost_upper_bound_usd': cost+self.stats['cache_storage_upper_bound_usd'],
                'pricing_per_million': prices, 'elapsed_seconds': time.monotonic()-started,
                'http_retries': getattr(self.provider.transport, 'retries', 0)}


def run(config: dict, *, chunks_file: Path | None = None, retry_uncertain=False, provider=None) -> dict:
    started = time.monotonic()
    input_dir, output_dir = Path(config['input_dir']), Path(config['output_dir'])
    files = sorted({p for pattern in config['include'] for p in input_dir.glob(pattern) if p.is_file()})
    if not files:
        raise ValueError('No input JSON files match include patterns')
    documents = []
    for path in files:
        doc = load_document(path, input_dir)
        if doc:
            documents.append(doc)
    if config.get('max_documents'):
        documents = documents[:config['max_documents']]
    if len({doc.document_id for doc in documents}) != len(documents):
        raise ValueError('Duplicate source document IDs in selected inputs. Select one version per document or assign distinct source IDs before freezing chunks.')
    imported = existing_chunks(chunks_file, documents) if chunks_file else None
    all_chunks, selected = {}, []
    for doc in documents:
        chunks = imported[doc.document_id] if imported else make_chunks(doc, config['chunk_size'], config['chunk_overlap'])
        if config.get('max_chunks_per_document'):
            chunks = chunks[:config['max_chunks_per_document']]
        all_chunks[doc.document_id] = chunks
        selected.extend(chunks)
    if not selected:
        raise ValueError('No chunks selected')
    plan = {'documents': len(documents), 'chunks': len(selected), 'provider': config['provider'], 'model': config['model'],
            'sample_limited': bool(config.get('max_documents') or config.get('max_chunks_per_document')),
            'input_files': [doc.metadata['source'] for doc in documents],
            'languages': sorted({chunk['language'] for chunk in selected})}
    if config['dry_run']:
        template = Path(config['prompt_file']).read_text(encoding='utf-8')
        upper_bound = sum(len((SYSTEM+source_prefix(doc)+template.format(
            chunk_content=chunk['original_text'], language='Arabic' if chunk['language'] == 'ar' else 'English',
            max_context_words=config['max_context_words'])).encode('utf-8'))+256
            for doc in documents for chunk in all_chunks[doc.document_id])
        plan.update(dry_run=True, api_calls=0, elapsed_seconds=time.monotonic()-started,
                    conservative_input_token_upper_bound=upper_bound)
        with process_lock(Path(config['checkpoint'])):
            atomic_jsonl(output_dir/'traditional.jsonl', selected)
            atomic_json(output_dir/'dry_run.json', plan)
        return plan
    checkpoint = Path(config['checkpoint'])
    with process_lock(checkpoint):
        atomic_jsonl(output_dir/'traditional.jsonl', selected)
        store = Checkpoint(checkpoint)
        enricher = Enricher(config, store, provider, retry_uncertain=retry_uncertain)
        try:
            rows = []
            for doc in documents:
                prepared = [(chunk, enricher.scope(doc, chunk)) for chunk in all_chunks[doc.document_id]]
                groups = {}
                for chunk, scope in prepared:
                    groups.setdefault(digest(scope['prefix']), []).append((chunk, scope))
                by_id = {}
                for group in groups.values():
                    # Warm each distinct document/section cache before concurrent reads.
                    row = enricher.enrich(*group[0])
                    by_id[row['chunk_id']] = row
                    pool = ThreadPoolExecutor(max_workers=config['concurrency'])
                    futures = [pool.submit(enricher.enrich, *pair) for pair in group[1:]]
                    try:
                        for future in futures:
                            result = future.result()
                            by_id[result['chunk_id']] = result
                    except BaseException:
                        for future in futures:
                            future.cancel()
                        pool.shutdown(wait=True, cancel_futures=True)
                        raise
                    else:
                        pool.shutdown(wait=True)
                rows.extend(by_id[chunk['chunk_id']] for chunk, _ in prepared)
            for baseline, row in zip(selected, rows):
                assert baseline['original_text'] == row['original_text']
                assert baseline['metadata'] == row['metadata']
                assert row['contextualized_text'] == row['generated_context']+'\n\n'+row['original_text']
            atomic_jsonl(output_dir/'contextualized.jsonl', rows)
            report = {**plan, **enricher.report(started), 'completed': True,
                      'checkpoint': str(checkpoint), 'original_text_and_metadata_preserved': True}
            atomic_json(output_dir/'usage.json', report)
            return report
        except BaseException as exc:
            atomic_json(output_dir/'usage.json', {**plan, **enricher.report(started), 'completed': False, 'error_type': type(exc).__name__})
            raise
        finally:
            store.close()


def main():
    raise SystemExit('External API execution has been retired. Use python -m chunking.codex_contexts assemble or python -m chunking.master contextualize for the Codex-authored dataset.')
    parser = argparse.ArgumentParser(description='FinRoute contextual chunk enrichment only; no embeddings or retrieval')
    parser.add_argument('--config', type=Path, default=ROOT/'config'/'contextual.json')
    parser.add_argument('--input-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--model')
    parser.add_argument('--concurrency', type=int)
    parser.add_argument('--max-documents', type=int)
    parser.add_argument('--max-chunks-per-document', type=int)
    parser.add_argument('--chunks-file', type=Path, help='Frozen baseline JSONL to preserve existing chunk IDs and boundaries')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--full-dataset', action='store_true', help='Remove sample limits only AFTER reviewing sample outputs')
    parser.add_argument('--retry-uncertain', action='store_true', help='Explicitly permit reissuing ambiguous requests; may incur duplicate charges')
    args = parser.parse_args()
    config = load_config(args.config)
    for key in ('input_dir', 'output_dir', 'checkpoint', 'model', 'concurrency', 'max_documents', 'max_chunks_per_document'):
        value = getattr(args, key)
        if value is not None:
            config[key] = str(value.resolve()) if isinstance(value, Path) else value
    if args.dry_run:
        config['dry_run'] = True
    if args.full_dataset:
        config['max_documents'] = config['max_chunks_per_document'] = None
    try:
        validate_config(config)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        result = run(config, chunks_file=args.chunks_file, retry_uncertain=args.retry_uncertain)
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
