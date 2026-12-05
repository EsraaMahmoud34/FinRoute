import copy
import json
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError, URLError

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from chunking.chunking import existing_chunks, load_document, make_chunks
from chunking.context_checkpoint import Checkpoint, process_lock
from chunking.context_providers import APIError, Provider, Transport, UncertainRequest
from chunking.contextualize import Enricher, load_config, run, validate_config

ROOT = Path(__file__).resolve().parents[1]


class FakeProvider:
    def __init__(self, text='This passage gives requirements within the source document.'):
        self.text, self.calls, self.caches = text, 0, 0
        self.transport = SimpleNamespace(retries=0)
        self.lock = threading.Lock()
        self.uncertain = False

    def count_tokens(self, prefix, query):
        return (len(prefix)+len(query))//4

    def create_cache(self, prefix):
        self.caches += 1
        return {'name': 'cachedContents/test', 'expires': time.time()+300, 'tokens': 3000}

    def generate(self, prefix, query, remote=None):
        with self.lock:
            self.calls += 1
        if self.uncertain:
            raise UncertainRequest('Simulated response lost')
        return {'text': self.text, 'usage': {'input': 100, 'output': 20, 'cache_read': 200, 'cache_write': 0}}

    def unpack(self, response):
        return response['text'], response['usage'], True


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = load_config(ROOT/'config/contextual.json')
        self.config.update(input_dir=str(self.root/'input'), output_dir=str(self.root/'output'),
                           checkpoint=str(self.root/'state.sqlite3'), include=['*.json'],
                           max_documents=None, max_chunks_per_document=None, chunk_size=120,
                           chunk_overlap=20, context_window=100000, max_output_tokens=100,
                           explicit_cache=False)
        Path(self.config['input_dir']).mkdir()
        self.data = {'schema_version': '4.2', 'document': {'doc_id': 'doc', 'title': 'Bank rules', 'language': 'en', 'custom': {'keep': True}},
                     'links': [{'relationship': 'source', 'id': 'keep'}],
                     'pages': [{'page_no': 1, 'custom_page': 'keep', 'blocks': [
                         {'type': 'heading', 'text': 'Bank rules', 'custom_block': 9},
                         {'type': 'text', 'text': ('Banks must retain original records and apply these requirements. '*12)},
                         {'type': 'text', 'text': None, 'warnings': ['unreadable source region']},
                     ]}]}
        self.path = Path(self.config['input_dir'])/'doc.json'
        self.path.write_text(json.dumps(self.data), encoding='utf-8')
        self.doc = load_document(self.path, self.path.parent)

    def enricher(self, fake=None, config=None):
        store = Checkpoint(Path(self.config['checkpoint']))
        self.addCleanup(store.close)
        return Enricher(config or self.config, store, fake or FakeProvider())

    def test_chunks_are_verbatim_stable_and_cover_document(self):
        chunks = make_chunks(self.doc, 120, 20)
        self.assertEqual(chunks, make_chunks(self.doc, 120, 20))
        covered = set()
        for chunk in chunks:
            a, b = chunk['metadata']['char_start'], chunk['metadata']['char_end']
            self.assertEqual(chunk['original_text'], self.doc.content[a:b])
            covered.update(range(a, b))
        self.assertEqual(covered, set(range(len(self.doc.content))))

    def test_full_metadata_and_empty_block_metadata_retained(self):
        chunk = make_chunks(self.doc)[0]
        self.assertEqual(chunk['metadata']['ingestion_metadata']['document'], self.data['document'])
        self.assertEqual(chunk['metadata']['links'], self.data['links'])
        self.assertEqual(chunk['metadata']['non_text_blocks'][0]['block']['warnings'], ['unreadable source region'])
        self.assertEqual(chunk['metadata']['ingestion_blocks'][0]['block']['custom_block'], 9)
        self.assertEqual(chunk['metadata']['ingestion_pages'][0]['custom_page'], 'keep')

    def test_overlap_starts_at_word_boundary(self):
        for chunk in make_chunks(self.doc, 120, 20)[1:]:
            position = chunk['metadata']['char_start']
            self.assertTrue(self.doc.content[position-1].isspace())

    def test_frozen_baseline_ids_and_arbitrary_metadata_preserved(self):
        chunk = make_chunks(self.doc)[0]
        chunk['chunk_id'] = 'external-id'
        chunk['metadata']['experiment'] = {'opaque': [1, 2]}
        baseline = self.root/'baseline.jsonl'
        baseline.write_text(json.dumps(chunk)+'\n', encoding='utf-8')
        self.assertEqual(existing_chunks(baseline, [self.doc])['doc'], [chunk])

    def test_bad_baseline_and_duplicate_ids_rejected(self):
        chunk = make_chunks(self.doc)[0]
        baseline = self.root/'baseline.jsonl'
        baseline.write_text((json.dumps(chunk)+'\n')*2, encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            existing_chunks(baseline, [self.doc])

    def test_persistent_cache_and_metadata_preservation(self):
        fake = FakeProvider()
        enrich = self.enricher(fake)
        chunk = make_chunks(self.doc)[0]
        before = copy.deepcopy(chunk)
        scope = enrich.scope(self.doc, chunk)
        first = enrich.enrich(chunk, scope)
        second = enrich.enrich(chunk, scope)
        self.assertEqual(first, second)
        self.assertEqual(fake.calls, 1)
        self.assertEqual(first['metadata'], before['metadata'])
        self.assertEqual(first['original_text'], before['original_text'])
        self.assertTrue(first['contextualized_text'].endswith(before['original_text']))

    def test_concurrent_duplicates_generate_once(self):
        fake = FakeProvider()
        enrich = self.enricher(fake)
        chunk = make_chunks(self.doc)[0]
        scope = enrich.scope(self.doc, chunk)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: enrich.enrich(chunk, scope), range(8)))
        self.assertEqual(fake.calls, 1)
        self.assertEqual(len(results), 8)

    def test_reviewed_context_survives_resume_with_raw_response_retained(self):
        fake = FakeProvider()
        enrich = self.enricher(fake)
        chunk = make_chunks(self.doc)[0]
        scope = enrich.scope(self.doc, chunk)
        first = enrich.enrich(chunk, scope)
        key = first['contextualization']['request_key']
        reviewed = 'This passage describes the original bank record requirements.'
        enrich.store.save_request(key, 'reviewed', context=reviewed)
        second = enrich.enrich(chunk, scope)
        self.assertEqual(second['generated_context'], reviewed)
        self.assertTrue(second['contextualization']['source_reviewed_language_edit'])
        self.assertEqual(json.loads(enrich.store.request(key)['response'])['text'], fake.text)
        self.assertEqual(fake.calls, 1)

    def test_arabic_context_and_original_preserved(self):
        self.data['document']['language'] = 'ar'
        self.data['pages'][0]['blocks'] = [{'type': 'text', 'text': 'يلتزم البنك بالاحتفاظ بالسجلات الأصلية وفق أحكام هذه اللائحة.'}]
        self.path.write_text(json.dumps(self.data), encoding='utf-8')
        doc = load_document(self.path, self.path.parent)
        chunk = make_chunks(doc)[0]
        enrich = self.enricher(FakeProvider('يوضح هذا المقطع متطلبات الاحتفاظ بالسجلات ضمن اللائحة.'))
        self.assertEqual(enrich.enrich(chunk, enrich.scope(doc, chunk))['original_text'], chunk['original_text'])

    def test_unsupported_numbers_rejected_without_rebilling(self):
        fake = FakeProvider('This passage concerns Circular 999999999.')
        enrich = self.enricher(fake)
        chunk = make_chunks(self.doc)[0]
        scope = enrich.scope(self.doc, chunk)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, 'numeric'):
                enrich.enrich(chunk, scope)
        self.assertEqual(fake.calls, 1)

    def test_language_and_length_validation(self):
        enrich = self.enricher()
        chunk = make_chunks(self.doc)[0]
        scope = enrich.scope(self.doc, chunk)
        with self.assertRaisesRegex(ValueError, 'language'):
            enrich.validate_context('هذا سياق عربي فقط', chunk, scope, True)
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            enrich.validate_context('word '*81, chunk, scope, True)

    def test_uncertain_outcome_not_automatically_reissued(self):
        fake = FakeProvider()
        fake.uncertain = True
        enrich = self.enricher(fake)
        chunk = make_chunks(self.doc)[0]
        scope = enrich.scope(self.doc, chunk)
        for _ in range(2):
            with self.assertRaises(UncertainRequest):
                enrich.enrich(chunk, scope)
        self.assertEqual(fake.calls, 1)

    def test_section_fallback_keeps_chunk_whole(self):
        self.data['pages'][0]['blocks'] = [item for i in range(8) for item in (
            {'type': 'heading', 'text': f'Section {i}'}, {'type': 'text', 'text': ('Bank records and controls. '*50)})]
        self.path.write_text(json.dumps(self.data), encoding='utf-8')
        doc = load_document(self.path, self.path.parent)
        config = {**self.config, 'context_window': 2200}
        enrich = self.enricher(config=config)
        chunk = make_chunks(doc, 300, 30)[7]
        scope = enrich.scope(doc, chunk)
        self.assertNotEqual(scope['type'], 'full_document')
        self.assertIn(chunk['original_text'], scope['prefix'])
        self.assertIn('SECTION-BASED FALLBACK', scope['prefix'])

    def test_too_small_context_fails_without_truncation(self):
        enrich = self.enricher(config={**self.config, 'context_window': 150})
        chunk = make_chunks(self.doc)[0]
        with self.assertRaisesRegex(ValueError, 'nothing was truncated'):
            enrich.scope(self.doc, chunk)

    def test_explicit_remote_cache_created_once_and_reused(self):
        fake = FakeProvider()
        config = {**self.config, 'explicit_cache': True, 'cache_min_tokens': 0}
        enrich = self.enricher(fake, config)
        prefix = 'Full source document.'
        self.assertEqual(enrich.cache_for(prefix), 'cachedContents/test')
        self.assertEqual(enrich.cache_for(prefix), 'cachedContents/test')
        self.assertEqual(fake.caches, 1)

    def test_rejected_expired_remote_cache_retries_full_source_once(self):
        class ExpiringProvider(FakeProvider):
            def generate(self, prefix, query, remote=None):
                if remote:
                    raise APIError(404, 'NOT_FOUND')
                return super().generate(prefix, query, remote)
        fake = ExpiringProvider()
        enrich = self.enricher(fake, {**self.config, 'explicit_cache': True, 'cache_min_tokens': 0})
        chunk = make_chunks(self.doc)[0]
        enrich.enrich(chunk, enrich.scope(self.doc, chunk))
        self.assertEqual(fake.calls, 1)
        self.assertEqual(enrich.stats['api_generations'], 1)

    def test_prompt_change_invalidates_context_cache_without_rechunking(self):
        fake = FakeProvider()
        enrich = self.enricher(fake)
        chunk = make_chunks(self.doc)[0]
        scope = enrich.scope(self.doc, chunk)
        first = enrich.enrich(chunk, scope)
        enrich.template += '\nUse exact regulatory names.'
        second = enrich.enrich(chunk, scope)
        self.assertEqual(fake.calls, 2)
        self.assertEqual(first['chunk_id'], second['chunk_id'])
        self.assertEqual(first['original_text'], second['original_text'])
        self.assertNotEqual(first['contextualization']['request_key'], second['contextualization']['request_key'])

    def test_crash_after_paid_response_resumes_without_paid_calls(self):
        self.config['max_chunks_per_document'] = 1
        fake = FakeProvider()
        from chunking import contextualize
        real_write = contextualize.atomic_jsonl
        def fail_export(path, rows):
            if path.name == 'contextualized.jsonl':
                raise OSError('Simulated export crash')
            return real_write(path, rows)
        with patch.object(contextualize, 'atomic_jsonl', side_effect=fail_export):
            with self.assertRaises(OSError):
                run(self.config, provider=fake)
        second = run(self.config, provider=fake)
        self.assertEqual(fake.calls, 1)
        self.assertEqual(second['api_generations'], 0)
        self.assertEqual(second['persistent_cache_hits'], 1)
        self.assertEqual(second['estimated_generation_cost_usd'], 0)

    def test_dry_run_uses_no_provider(self):
        fake = FakeProvider()
        report = run({**self.config, 'dry_run': True}, provider=fake)
        self.assertEqual(report['api_calls'], 0)
        self.assertEqual(fake.calls, 0)

    def test_invalid_cli_override_limits_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'max_documents'):
            validate_config({**self.config, 'max_documents': -1})
        with self.assertRaisesRegex(ValueError, 'concurrency'):
            validate_config({**self.config, 'concurrency': 0})

    def test_token_accounting_includes_gemini_thinking_and_cache(self):
        provider = Provider(self.config)
        response = {'usageMetadata': {'promptTokenCount': 1000, 'cachedContentTokenCount': 800,
                                     'candidatesTokenCount': 30, 'thoughtsTokenCount': 40},
                    'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'text': 'Short context'}]}}]}
        _, usage, complete = provider.unpack(response)
        self.assertTrue(complete)
        self.assertEqual(usage, {'input': 200, 'output': 70, 'cache_read': 800, 'cache_write': 0})

    def test_anthropic_document_cache_breakpoint(self):
        class Recorder:
            retries = 0
            def request(self, url, headers, body, **kwargs):
                self.body = body
                return {}
        transport = Recorder()
        provider = Provider({**self.config, 'provider': 'anthropic', 'explicit_cache': True}, transport)
        with patch.dict('os.environ', {'ANTHROPIC_API_KEY': 'test-only'}):
            provider.generate('Entire source', 'Original chunk')
        blocks = transport.body['messages'][0]['content']
        self.assertEqual(blocks[0]['cache_control'], {'type': 'ephemeral', 'ttl': '5m'})
        self.assertNotIn('cache_control', blocks[1])

    def test_rate_limit_backoff_and_no_secret_in_errors(self):
        config = {**self.config, 'retries': 1, 'retry_base_seconds': 0}
        error = HTTPError('https://example.test', 429, 'rate limit', {}, None)
        with patch('urllib.request.urlopen', side_effect=[error, error]), patch('time.sleep') as sleep:
            with self.assertRaisesRegex(RuntimeError, '429'):
                Transport(config).request('https://example.test', {'x-goog-api-key': 'test-secret'}, {}, paid=True)
        self.assertEqual(sleep.call_count, 1)
        with patch('urllib.request.urlopen', side_effect=URLError('test-secret')):
            with self.assertRaises(UncertainRequest) as caught:
                Transport(config).request('https://example.test', {}, {}, paid=True)
        self.assertNotIn('test-secret', str(caught.exception))

    def test_process_lock_blocks_duplicate_writer(self):
        path = self.root/'test.sqlite3'
        with process_lock(path):
            with self.assertRaisesRegex(RuntimeError, 'Another process'):
                with process_lock(path):
                    pass


if __name__ == '__main__':
    unittest.main()
