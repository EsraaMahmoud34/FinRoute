"""Boundary, overlap, metadata and Unicode tests; no model/API inference."""
import copy
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from chunking import chunking_strategies as strategies
from chunking.chunking import Document


class CharacterTokens:
    name = 'character-test-tokenizer'

    def count(self, text):
        return len(text)

    def boundaries(self, text):
        return [(i, i + 1) for i in range(len(text))]

    overlap_start = strategies.BGETokenizer.overlap_start


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokens()

    def check_ranges(self, text, ranges, limit=512):
        coverage = bytearray(len(text))
        last_start, last_end = -1, 0
        for start, end in ranges:
            self.assertGreater(start, last_start)
            self.assertGreater(end, last_end)
            self.assertLessEqual(self.tokenizer.count(text[start:end]), limit)
            coverage[start:end] = b'\1' * (end-start)
            last_start, last_end = start, end
        self.assertTrue(all(c or t.isspace() for c, t in zip(coverage, text)))

    def test_recursive_uses_langchain_and_preserves_repeated_source_offsets(self):
        text = ('يلتزم البنك. Keep records!\n\n' * 100) + ('A' * 1400)
        with patch.object(strategies, 'RecursiveCharacterTextSplitter',
                          wraps=strategies.RecursiveCharacterTextSplitter) as splitter:
            spans = list(strategies.recursive_ranges(text, self.tokenizer))
        splitter.assert_called_once()
        self.check_ranges(text, spans)

    def test_sentence_boundaries_support_arabic_english_decimals_and_abbreviations(self):
        text = 'Dr. Smith reports 3.14 percent. يحتفظ البنك بالسجلات؟ Yes!'
        actual = [text[a:b].strip() for a, b in strategies.sentence_spans(text)]
        self.assertEqual(actual, ['Dr. Smith reports 3.14 percent.', 'يحتفظ البنك بالسجلات؟', 'Yes!'])

    def test_sentence_packing_keeps_complete_sentences_and_complete_overlap(self):
        text = 'The bank retains records. ' * 70
        spans = list(strategies.sentence_ranges(text, self.tokenizer))
        self.check_ranges(text, spans)
        boundaries = {a for a, _ in strategies.sentence_spans(text)}
        for index, (a, b) in enumerate(spans):
            self.assertIn(a, boundaries)
            if index:
                overlap = spans[index-1][1] - a
                self.assertGreater(overlap, 0)
                self.assertLessEqual(overlap, 64)

    def test_oversized_sentence_uses_token_windows_and_progresses(self):
        text = 'س' * 1800 + '. Another sentence.'
        spans = list(strategies.sentence_ranges(text, self.tokenizer))
        self.check_ranges(text, spans)
        self.assertEqual(spans[0], (0, 512))
        self.assertEqual(spans[1][0], 448)

    def test_fixed_size_windows_ignore_word_and_sentence_boundaries(self):
        text = ('word. كلمة؟ ' * 600)[:5000]
        spans = list(strategies.fixed_character_ranges(text))
        self.assertEqual(spans, [(0, 2048), (1792, 3840), (3584, 5000)])
        self.check_ranges(text, spans, limit=2048)

    def test_overlap_does_not_emit_a_duplicate_tail_before_a_full_size_unit(self):
        text = 'First sentence. ' * 20 + 'End. ' + 'x' * 700 + '.'
        spans = list(strategies.sentence_ranges(text, self.tokenizer))
        self.check_ranges(text, spans)

    def test_metadata_and_ids_preserved_and_validation_rejects_tampering(self):
        text = 'First sentence. نص عربي؟ ' * 30
        meta = {'source': 'Circulars/example.json', 'document': {'title': 'Example'},
                'custom': {'nested': ['preserve']}}
        doc = Document('existing-document-id', text, meta,
                       [{'start': 0, 'end': len(text), 'page_no': 3, 'block': {'type': 'text'}}])
        original = copy.deepcopy(meta)
        all_ids = set()
        for strategy, ranges in [('recursive', strategies.recursive_ranges),
                                 ('sentence', strategies.sentence_ranges),
                                 ('fixed_character', strategies.fixed_character_ranges)]:
            records = strategies.make_records(doc, strategy, ranges, self.tokenizer)
            strategies.validate_records(records, {doc.document_id: doc}, self.tokenizer, strategy, all_ids)
            self.assertEqual(records[0]['document_id'], doc.document_id)
            self.assertEqual(records[0]['metadata']['page_numbers'], [3])
            bad = copy.deepcopy(records)
            bad[0]['metadata']['char_start'] += 1
            with self.assertRaises(AssertionError):
                strategies.validate_records(bad, {doc.document_id: doc}, self.tokenizer, strategy, set())
        self.assertEqual(meta, original)


class RealBGETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = Path(os.environ.get('BGE_TOKENIZER_MODEL', 'C:/external/bge-m3-tokenizer/sentencepiece.bpe.model'))
        if not model.is_file():
            raise unittest.SkipTest('Set BGE_TOKENIZER_MODEL to a local BGE-M3 SentencePiece model')
        cls.tokenizer = strategies.BGETokenizer(model)

    def test_utf8_offsets_are_converted_to_character_offsets(self):
        text = 'يلتزم البنك. Hello bank 👋'
        spans = self.tokenizer.boundaries(text)
        self.assertEqual(''.join(text[a:b] for a, b in spans), text)

    def test_real_token_limits_with_unicode_long_sentences_and_repeated_text(self):
        texts = [('يلتزم البنك بحفظ السجلات وحماية حقوق العملاء ' * 150) + '.',
                 '👋' * 1400 + '.', 'Mixed العربية. ' * 800]
        for text in texts:
            for ranges in [strategies.recursive_ranges, strategies.sentence_ranges]:
                covered = bytearray(len(text))
                for a, b in ranges(text, self.tokenizer):
                    self.assertLessEqual(self.tokenizer.count(text[a:b]), 512)
                    self.assertLessEqual(b, len(text))
                    covered[a:b] = b'\1' * (b-a)
                self.assertTrue(all(c or t.isspace() for c, t in zip(covered, text)))


if __name__ == '__main__':
    unittest.main()
