"""Deterministic tests for local Codex batch preparation and assembly."""
import copy
import json
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from chunking import codex_contexts


class CodexBatchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'module'
        self.root.mkdir()
        (self.root / 'config').mkdir()
        (self.root / 'data').mkdir()
        original_template = codex_contexts.ROOT / 'config/contextual_codex_v1.txt'
        (self.root / 'config/contextual_codex_v1.txt').write_text(
            original_template.read_text(encoding='utf-8'), encoding='utf-8')
        self.addCleanup(patch.stopall)
        patch.object(codex_contexts, 'ROOT', self.root).start()
        patch('socket.create_connection', side_effect=AssertionError('Network forbidden')).start()
        patch('urllib.request.urlopen', side_effect=AssertionError('External API forbidden')).start()
        patch('sentencepiece.SentencePieceProcessor', return_value=SimpleNamespace(
            encode=lambda text, **kwargs: text.split())).start()
        real_connect = codex_contexts.sqlite3.connect
        def tracked_connect(*args, **kwargs):
            connection = real_connect(*args, **kwargs)
            self.addCleanup(connection.close)
            return connection
        patch.object(codex_contexts.sqlite3, 'connect', side_effect=tracked_connect).start()
        self.output = self.root / 'data/experiment'
        self.output.mkdir()
        self.rows = [
            {'document_id': 'doc-en', 'chunk_id': 'chunk-en-1', 'language': 'en',
             'original_text': 'Banks must retain complete records.\n',
             'metadata': {'source': 'banking laws/example-en.json', 'page_numbers': [1], 'char_start': 0, 'char_end': 35,
                          'custom': {'nested': [1, 'keep']}, 'section_hierarchy': ['Records']},
             'custom_top_level': 'also retained'},
            {'document_id': 'doc-en', 'chunk_id': 'chunk-en-2', 'language': 'en',
             'original_text': 'The bank shall protect customer data.',
             'metadata': {'source': 'banking laws/example-en.json', 'page_numbers': [2], 'section_hierarchy': ['Privacy']}},
            {'document_id': 'doc-ar', 'chunk_id': 'chunk-ar-1', 'language': 'ar',
             'original_text': 'يلتزم البنك بحفظ السجلات الأصلية دون تعديل.',
             'metadata': {'source': 'Circulars/example-ar.json', 'page_numbers': [1], 'عنوان': 'السجلات', 'section_hierarchy': ['المادة الأولى']}}
        ]
        self.contexts = {
            'chunk-en-1': 'This provision establishes the bank record retention requirement.',
            'chunk-en-2': 'This provision addresses protection of banking customer data.',
            'chunk-ar-1': 'يتناول هذا النص التزام البنك بحفظ السجلات الأصلية.'}
        (self.output / 'baseline.jsonl').write_text(
            ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in self.rows), encoding='utf-8')
        scopes = {row['chunk_id']: {
            'prefix': 'Bank record and privacy requirements.' if row['language'] == 'en' else 'قواعد حفظ السجلات.',
            'type': 'section', 'char_start': 0, 'char_end': 90}
            for row in self.rows}
        (self.output / 'scopes.json').write_text(json.dumps(scopes, ensure_ascii=False), encoding='utf-8')

    def prepare(self, size=1):
        return codex_contexts.prepare_batches(self.output, batch_size=size)

    def write_results(self, manifest):
        for item in manifest:
            batch = json.loads(Path(item['file']).read_text(encoding='utf-8'))
            mapping = {row['chunk_id']: self.contexts[row['chunk_id']] for row in batch['chunks']}
            Path(item['result']).write_text(json.dumps(mapping, ensure_ascii=False), encoding='utf-8')

    def test_prepare_has_exact_ids_and_original_text_and_resumes(self):
        before = (self.output / 'baseline.jsonl').read_bytes()
        manifest = self.prepare(size=2)
        self.assertEqual(len(manifest), 2)
        actual = []
        for item in manifest:
            batch = json.loads(Path(item['file']).read_text(encoding='utf-8'))
            actual.extend(batch['chunks'])
        self.assertEqual({row['chunk_id'] for row in actual}, {row['chunk_id'] for row in self.rows})
        source = {row['chunk_id']: row for row in self.rows}
        for row in actual:
            self.assertEqual(row['text'], source[row['chunk_id']]['original_text'])
        self.assertEqual(codex_contexts.prepare_batches(self.output, batch_size=15), manifest)
        self.assertEqual((self.output / 'baseline.jsonl').read_bytes(), before)

    def test_assemble_preserves_every_baseline_field_without_network(self):
        original = copy.deepcopy(self.rows)
        manifest = self.prepare()
        self.write_results(manifest)
        report = codex_contexts.assemble(self.output)
        self.assertTrue(report['complete'])
        self.assertEqual(report['external_api_calls_for_codex_stage'], 0)
        self.assertEqual(report['contextualized_chunks'], len(self.rows))
        final = self.root.parent / 'contextual retrieval/chunked'
        result = [json.loads(line) for line in (final / 'dataset_b.contextualized.jsonl').read_text(encoding='utf-8').splitlines()]
        for baseline, enriched in zip(original, result):
            for field, value in baseline.items():
                self.assertEqual(enriched[field], value)
            self.assertEqual(enriched['generated_context'], self.contexts[baseline['chunk_id']])
            self.assertEqual(enriched['contextualized_text'], enriched['generated_context'] + '\n\n' + baseline['original_text'])
        self.assertEqual((final / 'dataset_a.baseline.jsonl').read_bytes(), (self.output / 'baseline.jsonl').read_bytes())
        for version, expected in [('baseline', original), ('contextualized', result)]:
            files = list((self.root.parent / 'contextual retrieval' / version).rglob('chunk_*.json'))
            actual = {row['chunk_id']: row for row in
                      (json.loads(path.read_text(encoding='utf-8')) for path in files)}
            self.assertEqual(actual, {row['chunk_id']: row for row in expected})
        self.assertEqual(self.rows, original)

    def test_missing_batch_is_incomplete_not_published_as_final(self):
        manifest = self.prepare()
        self.write_results(manifest)
        Path(manifest[0]['result']).unlink()
        report = codex_contexts.assemble(self.output)
        self.assertFalse(report['complete'])
        self.assertEqual(report['pending_chunks'], 1)
        self.assertEqual(report['contextualized_chunks'], len(self.rows) - 1)
        self.assertFalse((self.root.parent / 'contextual retrieval/chunked/dataset_b.contextualized.jsonl').exists())

    def test_mismatched_result_ids_are_reported(self):
        manifest = self.prepare()
        self.write_results(manifest)
        Path(manifest[0]['result']).write_text(json.dumps({'wrong-id': 'An unrelated record context.'}), encoding='utf-8')
        report = codex_contexts.assemble(self.output)
        self.assertFalse(report['complete'])
        self.assertEqual(report['pending_chunks'], 1)
        self.assertEqual(len(report['issues']), 1)
        self.assertIn('Result IDs differ', report['issues'][0]['error'])

    def test_changed_original_batch_text_is_rejected(self):
        manifest = self.prepare()
        self.write_results(manifest)
        path = Path(manifest[0]['file'])
        batch = json.loads(path.read_text(encoding='utf-8'))
        batch['chunks'][0]['text'] = 'Changed source text'
        path.write_text(json.dumps(batch), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'frozen baseline'):
            codex_contexts.assemble(self.output)


if __name__ == '__main__':
    unittest.main()
