import hashlib
import io
import tarfile
import unittest

from polarenc.new_domain_panel import _amazon_records, _encoded, _find_only_test, _git_blob, _lines, _social_rows


class TestNewDomainPanel(unittest.TestCase):
    def test_amazon_class_balanced_by_raw_id_and_uses_only_body(self):
        raw = ''.join(f'"{1 + i % 2}","TITLE","body {i} \\n text"\n' for i in range(8))
        rows = _amazon_records(io.StringIO(raw), per_class=4, keep=2, prefix='sample:', stopped=lambda: False)
        expected_ids = sorted(i for arm in (0, 1) for i in sorted(range(arm, 8, 2),
                              key=lambda i: (hashlib.sha256(f'sample:{i}'.encode()).digest(), i))[:2])
        self.assertEqual(rows, [(i, i % 2, f'body {i}   text') for i in expected_ids])
        with self.assertRaises(ValueError):
            _amazon_records(io.StringIO(raw), per_class=5, keep=2, prefix='sample:', stopped=lambda: False)
        self.assertIsNone(_amazon_records(io.StringIO(raw), per_class=4, keep=2, prefix='sample:', stopped=lambda: True))

    def test_rejects_duplicate_or_nonregular_test_member(self):
        def archive(types):
            file = io.BytesIO()
            with tarfile.open(fileobj=file, mode='w:gz') as tar:
                for type_ in types:
                    info = tarfile.TarInfo('only/test.csv')
                    info.type = type_
                    tar.addfile(info, io.BytesIO())
            file.seek(0)
            return file
        self.assertTrue(_find_only_test(archive([tarfile.REGTYPE]), 'fixture', 'only/test.csv', lambda: False))
        for types in ([], [tarfile.REGTYPE, tarfile.REGTYPE], [tarfile.SYMTYPE]):
            with self.subTest(types=types), self.assertRaises(ValueError):
                _find_only_test(archive(types), 'fixture', 'only/test.csv', lambda: False)

    def test_social_keeps_line_ids_and_excludes_only_neutral(self):
        text = _lines('first\nnot\u2028a break\n\nlast\n'.encode())
        rows, counts = _social_rows(text, ['0', '1', '0', '2'], 4)
        self.assertEqual(rows, [(0, 0, 'first'), (2, 0, ''), (3, 1, 'last')])
        self.assertEqual(counts, {'0': 2, '1': 1, '2': 1})
        with self.assertRaises(ValueError):
            _social_rows(text, ['0', '1', '1', '3'], 4)
        self.assertEqual(_git_blob(b'hello\n'), 'ce013625030ba8dba906f756967f9e9ca394464a')

    def test_stats_preserve_empty_and_truncated_input(self):
        tokens = 'x ' * 70
        split, metadata = _encoded([(2, 0, ''), (3, 1, tokens)], {'x': 2}, {}, lambda: False)
        self.assertEqual(split.ids.tolist(), [2, 3])
        self.assertEqual(split.mask.sum(dim=1).tolist(), [1, 64])
        self.assertEqual(metadata['median_raw_tokens'], 35)
        self.assertEqual(metadata['truncated_tokens'], 6)
        self.assertEqual(metadata['empty_rows'], 1)
        self.assertEqual(metadata['unknown_tokens'], 1)
        self.assertEqual(metadata['oov_tokens'], 0)
