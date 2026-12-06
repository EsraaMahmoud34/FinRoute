"""Contracts at the registry, dependency and relocated-resource boundaries."""
import ast
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from finroute.core import config
from finroute.core.registry import get, registered
from finroute.core.schemas import Document, EmbeddingResult
from finroute.chunking import master, codex_contexts
from finroute.chunking.chunking_strategies import BGETokenizer


class CharacterTokens:
    name = 'contract-test-characters'

    def encode(self, text, **kwargs):
        return list(text)

    def count(self, text):
        return len(text)

    def boundaries(self, text):
        return [(i, i + 1) for i in range(len(text))]

    overlap_start = BGETokenizer.overlap_start


class RegistryContracts(unittest.TestCase):
    def test_every_registered_text_chunker_preserves_source_and_metadata(self):
        names = {'fixed', 'structure_aware', 'recursive', 'sentence', 'fixed_character'}
        self.assertEqual(set(registered('chunker')), names | {'late_chunking'})
        text = 'Banks retain records. يحتفظ البنك بالسجلات. ' * 60
        metadata = {'source': 'example.json', 'document': {'title': 'Example'}, 'custom': [1, 2]}
        doc = Document('doc', text, metadata, [{'start': 0, 'end': len(text), 'page_no': 1, 'section': '',
                                               'block': {'type': 'text'}}])
        original = copy.deepcopy(doc)
        tokenizer = CharacterTokens()
        saved_encoder = master.ENC
        try:
            master.ENC = tokenizer
            master.count.cache_clear()
            for name in names:
                with self.subTest(chunker=name):
                    chunker = get('chunker', name)
                    rows = chunker(doc, 512, 64) if name in {'fixed', 'structure_aware'} else chunker(doc, tokenizer)
                    self.assertTrue(rows)
                    self.assertEqual(len({row['chunk_id'] for row in rows}), len(rows))
                    coverage = bytearray(len(text))
                    for row in rows:
                        meta = row['metadata']
                        a, b = meta['char_start'], meta['char_end']
                        self.assertEqual(row['original_text'], text[a:b])
                        self.assertEqual(row['document_id'], doc.document_id)
                        self.assertEqual(meta['custom'], metadata['custom'])
                        coverage[a:b] = b'\1' * (b-a)
                    self.assertTrue(all(c or t.isspace() for c, t in zip(coverage, text)))
                    self.assertEqual(doc, original)
        finally:
            master.ENC = saved_encoder
            master.count.cache_clear()

    def test_every_registered_embedder_preserves_the_chunk_contract(self):
        self.assertEqual(set(registered('embedder')), {'bge_m3'})
        for name in registered('embedder'):
            with self.subTest(embedder=name):
                class OfflineEmbedder(get('embedder', name)):
                    def __init__(self):
                        pass

                    def encode(self, texts):
                        return [EmbeddingResult(text, [1.0, 0.0]) for text in texts]

                source = {'document_id': 'doc', 'chunk_id': 'chunk', 'language': 'en',
                          'original_text': 'Bank records.', 'metadata': {'source': 'example.json'}}
                before = copy.deepcopy(source)
                result = OfflineEmbedder().embed_chunk_records([source])[0]
                self.assertEqual(result.chunk_id, source['chunk_id'])
                self.assertEqual(result.original_text, source['original_text'])
                self.assertEqual(result.metadata, source['metadata'])
                self.assertEqual(source, before)

    def test_registered_late_chunker_preserves_frozen_records(self):
        from test_late_chunking import LateChunkingTests, FakeEncoder
        fixture = LateChunkingTests()
        fixture.setUp()
        try:
            output, archive, report = get('chunker', 'late_chunking')(
                fixture.data, fixture.baseline, fixture.output, FakeEncoder(), 1024)
            rows = [json.loads(line) for line in (output/'chunks.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual([{k: row[k] for k in original} for row, original in zip(rows, fixture.rows)], fixture.rows)
            self.assertEqual(report['status'], 'complete')
            self.assertTrue(archive.is_file())
        finally:
            fixture.doCleanups()


class ArchitectureContracts(unittest.TestCase):
    def test_dependency_boundaries(self):
        allowed = {
            'core': {'core'}, 'ingestion': {'ingestion', 'core'},
            'chunking': {'chunking', 'core'}, 'embeddings': {'embeddings', 'core'},
            'stores': {'stores', 'core'},
            'retrieval': {'retrieval', 'core', 'embeddings', 'stores'},
            'routing': {'routing', 'core', 'retrieval'},
            'generation': {'generation', 'core'},
            'api': {'api', 'core', 'routing', 'retrieval', 'generation'},
        }
        package = Path(config.__file__).resolve().parents[1]
        for path in package.rglob('*.py'):
            component = path.relative_to(package).parts[0]
            if component not in allowed:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                imports = []
                if isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    imports = [node.module or '']
                for module in imports:
                    self.assertFalse(module == 'src' or module.startswith('src.'), str(path))
                    if module.startswith('finroute.'):
                        self.assertIn(module.split('.')[1], allowed[component], str(path))

    def test_schema_resources_exist_and_are_valid(self):
        from jsonschema import Draft202012Validator
        package = Path(config.__file__).resolve().parents[1]
        paths = [*package.glob('ingestion/schemas/*.json'), *package.glob('core/schema_files/*.json')]
        self.assertEqual(len(paths), 5)
        self.assertIn(config.SCHEMA_PATH, paths)
        for path in paths:
            with self.subTest(schema=path.name):
                Draft202012Validator.check_schema(json.loads(path.read_text(encoding='utf-8-sig')))

    def test_yaml_overrides_and_order_independent_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'base.yaml'
            path.write_text('qdrant:\n  url: http://localhost:6333\n  collection: chunks\n', encoding='utf-8')
            value = config.load_config(path, {'qdrant': {'collection': 'test'}})
            self.assertEqual(value['qdrant'], {'url': 'http://localhost:6333', 'collection': 'test'})
            self.assertEqual(config.config_hash(value), config.config_hash({'qdrant': dict(reversed(list(value['qdrant'].items())))}))

    def test_relocated_manifest_is_rebased_without_rewriting_it(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            folder = out/'codex_batches'
            folder.mkdir()
            manifest = folder/'manifest.json'
            manifest.write_text(json.dumps([{'file': 'C:\\old\\module\\data\\run\\codex_batches\\batch_001.json',
                                             'result': 'C:\\old\\module\\data\\run\\codex_batches\\batch_001.contexts.json'}]))
            before = manifest.read_bytes()
            value = codex_contexts.load_manifest(out)[0]
            self.assertEqual(Path(value['file']), folder/'batch_001.json')
            self.assertEqual(Path(value['result']), folder/'batch_001.contexts.json')
            self.assertEqual(manifest.read_bytes(), before)

    def test_core_storage_and_cli_import_without_model_backends(self):
        code = 'import sys; import finroute.core.schemas, finroute.stores.vector_store, finroute.cli; assert not {"torch", "FlagEmbedding", "docling", "qdrant_client"} & set(sys.modules)'
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
