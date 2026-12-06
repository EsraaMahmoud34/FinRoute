"""Offline checks for exact sources, token spans, persistence and interruptions."""
import ast
import json
import textwrap
import time
from types import SimpleNamespace
import tempfile
import unittest
from pathlib import Path

import numpy as np

from finroute.chunking import late_chunking as late


class FakeEncoder:
    dimension = 4
    description = {'model_id': 'test-only', 'dtype': 'float32', 'task': 'retrieval.passage'}

    def __init__(self, fail_after=None, oom_above=None):
        self.calls = 0
        self.fail_after = fail_after
        self.oom_above = oom_above

    def prepare(self, text, records):
        offsets = [(i,i+1) for i in range(len(text))]
        spans = late.token_spans(offsets,records)
        ids = [0,7] + [ord(c) for c in text] + [2]
        return {'input_ids':ids,'attention_mask':[1]*len(ids)}, late._extend_special_tokens(spans,1), spans

    def embed_encoded(self, encoded):
        ids=encoded['input_ids']
        if self.oom_above and len(ids) > self.oom_above:
            raise MemoryError('test OOM')
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError('simulated session interruption')
        self.calls += 1
        context = sum(ids)%71+1
        return np.array([[token, i+1, context, 1] for i,token in enumerate(ids)],dtype=np.float32)

    def pool(self, hidden, spans):
        self.last_hidden = hidden
        return late.normalize_vectors([hidden[a:b].sum(0)/(b-a) for a,b in spans], self.dimension)


class LateChunkingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root/'inputs/data'
        path = self.data/'jsons/Circulars/example.json'
        path.parent.mkdir(parents=True)
        self.text = ('يحفظ البنك السجلات. English records! ' * 100)[:3200]
        path.write_text(json.dumps({'document': {'doc_id': 'doc'}, 'pages': [
            {'page_no': 1, 'blocks': [{'type': 'text', 'text': self.text}]}]}, ensure_ascii=False), encoding='utf-8')
        (self.data/'source_paths.json').write_text(json.dumps({'Circulars/example.json': 'data/jsons/Circulars/example.json'}))
        self.baseline = self.root/'inputs/chunked/dataset_a.baseline.jsonl'
        self.baseline.parent.mkdir(parents=True)
        self.rows = []
        for start in range(0, len(self.text), 400):
            end = min(start+400, len(self.text))
            self.rows.append({'document_id': 'doc', 'chunk_id': f'doc:{start}', 'language': 'ar',
                              'original_text': self.text[start:end], 'metadata': {
                                  'source': 'Circulars/example.json', 'char_start': start,
                                  'char_end': end, 'page_numbers': [1], 'custom': {'preserve': True}}})
        self.baseline.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in self.rows), encoding='utf-8')
        self.output = self.root/'working/results'

    def test_real_inputs_and_saved_metadata_roundtrip(self):
        self.assertEqual(late.find_input_files(self.root/'inputs'), (self.data, self.baseline))
        before = self.baseline.read_bytes()
        output, archive, report = late.run_pipeline(self.data, self.baseline, self.output, FakeEncoder(), 1024)
        self.assertTrue(archive.is_file())
        self.assertEqual(report['chunks'], len(self.rows))
        self.assertTrue(report['vectors_l2_normalized'])
        saved = [json.loads(s) for s in (output/'chunks.jsonl').read_text(encoding='utf-8').splitlines()]
        for row, result in zip(self.rows, saved):
            self.assertEqual(row, {k: result[k] for k in row})
        self.assertEqual(self.baseline.read_bytes(), before)
        encoder = FakeEncoder(fail_after=0)
        _, _, resumed = late.run_pipeline(self.data, self.baseline, self.output, encoder, 1024)
        self.assertEqual(encoder.calls, 0)
        self.assertEqual(resumed['documents_report'][0]['resumed_chunks'], len(self.rows))

    def test_interrupted_run_resumes_from_attached_previous_outputs(self):
        with self.assertRaisesRegex(RuntimeError, 'interruption'):
            late.run_pipeline(self.data, self.baseline, self.output, FakeEncoder(fail_after=1), 1024)
        self.assertEqual(len(list(self.output.glob('*/checkpoints/token_windows/*/*.npz'))), 1)
        partial = self.root/'partial/results'
        _, _, stopped = late.run_pipeline(self.data, self.baseline, partial, FakeEncoder(), 1024,
                                          resume_roots=[self.output.parent], max_seconds=0)
        self.assertEqual(stopped['status'], 'partial')
        self.assertEqual(len(list(partial.glob('*/checkpoints/token_windows/*/*.npz'))), 1)
        fresh = self.root/'fresh/results'
        resumed_encoder = FakeEncoder()
        _, _, report = late.run_pipeline(self.data, self.baseline, fresh, resumed_encoder, 1024,
                                        resume_roots=[partial.parent])
        self.assertEqual(report['chunks'],len(self.rows))
        self.assertEqual(resumed_encoder.calls, len(late.macro_windows(len(self.text)+3,1024,256))-1)

    def test_oom_never_silently_changes_the_algorithm_or_context(self):
        with self.assertRaisesRegex(MemoryError,'OOM'):
            late.run_pipeline(self.data,self.baseline,self.output,FakeEncoder(oom_above=700),1024)

    def test_changed_source_or_unused_json_fails_before_inference(self):
        path = self.data/'jsons/Circulars/extra.json'
        path.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'coverage mismatch'):
            late.load_inputs(self.data, self.baseline)
        path.unlink()
        rows = json.loads(self.baseline.read_text(encoding='utf-8').splitlines()[0])
        rows['original_text'] = 'corrupted'
        self.baseline.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, 'Invalid original text'):
            late.load_inputs(self.data, self.baseline)

    def test_token_offsets_include_intersecting_tokens_and_exclude_adjacent_tokens(self):
        rows = [{'chunk_id': 'a', 'metadata': {'char_start': 2, 'char_end': 5}}]
        self.assertEqual(late.token_spans([(0, 2), (2, 4), (4, 6), (6, 7)], rows), [(1, 3)])
        self.assertEqual(late.macro_windows(12,8,2),[(0,8),(6,12)])
        self.assertEqual(late.macro_windows(8,8,2),[(0,8)])
        with self.assertRaises(ValueError):late.macro_windows(12,8,8)

    def test_incompatible_or_corrupt_checkpoints_are_rejected(self):
        path = self.root/'checkpoint.npz'
        late.save_checkpoint(path, 'old', [0], [[1, 0, 0, 0]], [{}], 1.0)
        with self.assertRaisesRegex(ValueError, 'Incompatible'):
            late.load_checkpoint(path, 'new', {0}, 4)
        with self.assertRaisesRegex(ValueError, 'indices'):
            late.load_checkpoint(path, 'old', {1}, 4)

    def test_graceful_timeout_produces_a_downloadable_partial_run(self):
        encoder = FakeEncoder()
        _, archive, report = late.run_pipeline(self.data, self.baseline, self.output,
                                               encoder, 1024, max_seconds=0)
        self.assertEqual(report['status'], 'partial')
        self.assertTrue(archive.is_file())
        self.assertEqual(encoder.calls, 0)


class ReferenceParityTests(unittest.TestCase):
    repo=Path('C:/external/late-chunking')

    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest('CPU PyTorch required for numerical reference parity tests')
        cls.torch=torch
        if not cls.repo.is_dir():
            raise unittest.SkipTest('Original reference checkout required for parity tests')

    def source_function(self, filename, name, class_method=False):
        source=(self.repo/filename).read_text(encoding='utf-8')
        nodes=ast.parse(source).body
        if class_method:nodes=next(n for n in nodes if isinstance(n,ast.ClassDef)).body
        node=next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name==name)
        code=textwrap.dedent('\n'.join(source.splitlines()[node.lineno-1:node.end_lineno]))
        space={'torch':self.torch}
        exec(code,space)
        return code,space[name]

    def test_vendored_pooling_and_special_token_functions_are_unchanged(self):
        own=ast.parse(Path(late.__file__).read_text(encoding='utf-8'))
        for filename,name,method in [('chunked_pooling/__init__.py','chunked_pooling',False),
                                     ('chunked_pooling/mteb_chunked_eval.py','_extend_special_tokens',True)]:
            code,_=self.source_function(filename,name,method)
            expected=ast.parse(code).body[0]
            actual=next(n for n in own.body if isinstance(n,ast.FunctionDef) and n.name==name)
            self.assertEqual(ast.dump(expected,include_attributes=False),ast.dump(actual,include_attributes=False))

    def test_numerical_pooling_parity_including_prompt_cls_and_sep(self):
        torch=self.torch
        _,extend=self.source_function('chunked_pooling/mteb_chunked_eval.py','_extend_special_tokens',True)
        _,pool=self.source_function('chunked_pooling/__init__.py','chunked_pooling')
        annotations=extend([(0,3),(3,6)],n_instruction_tokens=2)
        self.assertEqual(annotations,[(0,6),(6,10)])
        for dtype in [torch.float32,torch.float16]:
            hidden=torch.arange(40,dtype=dtype).reshape(1,10,4)/7
            expected=np.stack(pool([hidden],[annotations],max_length=None)[0])
            encoder=late.JinaEncoder.__new__(late.JinaEncoder);encoder.torch=torch;encoder.dimension=4
            actual=encoder.pool(hidden[0].numpy(),annotations)
            np.testing.assert_array_equal(actual,late.normalize_vectors(expected,4))

    def test_long_document_numerical_parity_with_original_overlap_function(self):
        torch=self.torch
        _,upstream=self.source_function('chunked_pooling/mteb_chunked_eval.py','_embed_with_overlap',True)
        class ToyModel:
            device=torch.device('cpu')
            def __call__(self,input_ids,attention_mask):
                ids=input_ids[0].tolist()
                values=[[v,i+1,sum(ids)%71+1,1] for i,v in enumerate(ids)]
                return [torch.tensor([values],dtype=torch.float32)]
        text='سجلات bank. '*350
        rows=[]
        for start in range(0,len(text),600):
            end=min(start+600,len(text))
            rows.append({'document_id':'doc','chunk_id':str(start),'metadata':{'char_start':start,'char_end':end}})
        encoder=FakeEncoder();inputs,annotations,_=encoder.prepare(text,rows)
        for length in [1024,2048,8192]:
            settings=SimpleNamespace(long_late_chunking_embed_size=length,long_late_chunking_overlap_size=256)
            tensors={k:torch.tensor([v]) for k,v in inputs.items()}
            expected=upstream(settings,ToyModel(),tensors)[0].numpy()
            with tempfile.TemporaryDirectory() as temp:
                result=late.encode_document({'text':text},rows,encoder,length,256,Path(temp),'f'*64,[],float('inf'))
                vectors,provenance,_,_=result
                np.testing.assert_array_equal(encoder.last_hidden,expected)
                expected_vectors=late.normalize_vectors([expected[a:b].sum(0)/(b-a) for a,b in annotations],4)
                np.testing.assert_array_equal(vectors,expected_vectors)
                self.assertEqual(len(provenance),len(rows))


if __name__ == '__main__':
    unittest.main()
