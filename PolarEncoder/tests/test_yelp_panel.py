"""Exercise the Yelp loader only with locally generated synthetic tarballs."""

import csv
import hashlib
import io
import json
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from polarenc import yelp_panel as panel
from polarenc.data import DataSplit


class YelpPanelTests(unittest.TestCase):
    vocab = dict(zip(('<pad>', '<unk>', 'hello', 'world', ',', '"', 'film', '<', 'br', '>', '\\', 'tfilm'),
                     range(12), strict=True))
    basic = b'"1","hello"\n"2","world"\n'

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.archive = Path(tmp.name) / 'synthetic.tgz'

    def make_archive(self, entries):
        with tarfile.open(self.archive, 'w:gz') as package:
            for name, contents in entries:
                info = tarfile.TarInfo(name)
                if contents is None:
                    info.type = tarfile.SYMTYPE
                    info.linkname = 'ignored.csv'
                    package.addfile(info)
                else:
                    info.size = len(contents)
                    package.addfile(info, io.BytesIO(contents))
        return hashlib.sha256(self.archive.read_bytes()).hexdigest()

    def load(self, digest, *, per_label=1, **kwargs):
        with (patch.object(panel, 'YELP_SHA256', digest),
              patch.object(panel, 'YELP_PER_LABEL', per_label)):
            return panel.load_yelp(self.archive, self.vocab, **kwargs)

    def test_release_constants(self):
        self.assertEqual(panel.YELP_SOURCE, 'https://s3.amazonaws.com/fast-ai-nlp/yelp_review_polarity_csv.tgz')
        self.assertEqual(panel.YELP_SHA256, '528f22e286cad085948acbc3bea7e58188416546b0e364d0ae4ca0ce666abe35')
        self.assertEqual(panel.YELP_MEMBER, 'yelp_review_polarity_csv/test.csv')
        self.assertEqual(panel.YELP_PER_LABEL, 19_000)

    def test_streams_exact_member_after_proof_and_encodes_every_record_in_order(self):
        review = r'Ｈello\nWorld, "film"<br>'
        rows = [('2', review), ('1', 'film ' * 64 + 'tail extra'), ('2', ' \u2003 '), ('1', review),
                ('1', 'hello\nworld'), ('2', r'unknown\tfilm')]
        csv_text = io.StringIO(newline='')
        csv.writer(csv_text, quoting=csv.QUOTE_ALL).writerows(rows)
        targets = [
            ('./' + panel.YELP_MEMBER, b'\xff'),
            (panel.YELP_MEMBER, csv_text.getvalue().encode('utf-8')),
            ('yelp_review_polarity_csv/train.csv', b'\xff'),
            ('other/' + panel.YELP_MEMBER, b'\xff'),
        ]
        digest = self.make_archive(targets)
        handles, packages, payloads = [], [], []
        real_path_open, real_tar_open, real_extractfile = Path.open, tarfile.open, tarfile.TarFile.extractfile

        def open_archive(path, mode):
            self.assertEqual((path, mode), (self.archive, 'rb'))
            handle = real_path_open(path, mode)
            handles.append(handle)
            return handle

        def open_tar(*, fileobj, mode):
            self.assertIs(fileobj, handles[0])
            self.assertEqual(fileobj.tell(), 0)
            self.assertEqual(mode, 'r|gz')
            package = real_tar_open(fileobj=fileobj, mode=mode)
            packages.append(package)
            return package

        def open_payload(package, member):
            self.assertEqual(len(packages), 2)
            self.assertTrue(packages[0].closed)
            self.assertIs(package, packages[1])
            payloads.append(member.name)
            return real_extractfile(package, member)

        with (patch.object(Path, 'open', open_archive), patch.object(tarfile, 'open', open_tar),
              patch.object(tarfile.TarFile, 'extractfile', open_payload),
              patch.object(tarfile.TarFile, 'extract', side_effect=AssertionError('disk extraction')),
              patch.object(tarfile.TarFile, 'extractall', side_effect=AssertionError('disk extraction'))):
            split, metadata = self.load(digest, per_label=3)

        self.assertEqual(len(handles), 1)
        self.assertTrue(handles[0].closed)
        self.assertTrue(all(package.closed for package in packages))
        self.assertEqual(payloads, [panel.YELP_MEMBER])
        self.assertEqual(list(self.archive.parent.iterdir()), [self.archive])
        self.assertIsInstance(split, DataSplit)
        self.assertEqual(split.ids.tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(split.labels.tolist(), [1, 0, 1, 0, 0, 1])
        self.assertEqual(split.tokens.shape, (6, 64))
        self.assertEqual(split.mask.shape, split.tokens.shape)
        for tensor in (split.ids, split.tokens, split.mask, split.labels):
            self.assertEqual(tensor.device.type, 'cpu')
            self.assertEqual(tensor.dtype, torch.bool if tensor is split.mask else torch.long)
        expected = [[2, 3, 4, 5, 6, 5, 7, 8, 9], [6] * 64, [1], [2, 3, 4, 5, 6, 5, 7, 8, 9],
                    [2, 3], [1, 10, 11]]
        self.assertEqual(split.tokens.tolist(), [row + [0] * (64 - len(row)) for row in expected])
        self.assertTrue(torch.equal(split.mask, split.tokens.ne(0)))
        self.assertEqual(metadata, {
            'dataset': 'Yelp Review Polarity', 'source': panel.YELP_SOURCE, 'archive_sha256': digest,
            'member': panel.YELP_MEMBER,
            'id_mapping': 'zero-based CSV record order; 1=negative (0), 2=positive (1)',
            'encoding': r'UTF-8; replace literal \n with spaces; normalize; truncate right; pad right; empty to a valid UNK',
            'max_len': 64, 'n': 6, 'label_counts': {'0': 3, '1': 3}, 'raw_tokens': 89,
            'truncated_tokens': 2, 'truncated_rows': 1, 'empty_rows': 1, 'oov_tokens': 1,
            'length': {'min': 1, 'max': 64, 'mean': 88 / 6, 'histogram': {'1': 1, '2': 1, '3': 1, '9': 2, '64': 1}},
            'valid_tokens': 88, 'pad_tokens': 296, 'unknown_tokens': 2, 'unknown_token_rate': 2 / 88,
            'rows_with_unknown': 2, 'all_unknown_rows': 1,
        })
        self.assertEqual(metadata, json.loads(json.dumps(metadata, allow_nan=False)))

    def test_wrong_digest_fails_before_any_tar_open(self):
        digest = self.make_archive([(panel.YELP_MEMBER, self.basic)])
        with self.archive.open('ab') as handle:
            handle.write(b'changed compressed bytes')
        with (patch.object(tarfile, 'open', side_effect=AssertionError('unverified tar opened')),
              self.assertRaisesRegex(ValueError, 'SHA-256 mismatch')):
            self.load(digest)

    def test_missing_duplicate_and_nonregular_members_fail_before_payload_open(self):
        for entries, error in (
            ([('./' + panel.YELP_MEMBER, self.basic)], 'Missing Yelp test member'),
            ([(panel.YELP_MEMBER, b'\xff'), (panel.YELP_MEMBER, self.basic)], 'Duplicate Yelp test member'),
            ([(panel.YELP_MEMBER, None)], 'not a regular file'),
        ):
            with self.subTest(error=error):
                digest = self.make_archive(entries)
                with (patch.object(tarfile.TarFile, 'extractfile', side_effect=AssertionError('payload opened')),
                      self.assertRaisesRegex(ValueError, error)):
                    self.load(digest)

    def test_noncanonical_and_malformed_csv(self):
        for contents, error in (
            (b'"label","review"\n' + self.basic, 'record 0: expected label'),
            (b'"0","hello"\n', 'record 0: expected label'),
            (b'"2 ","hello"\n', 'record 0: expected label'),
            (b'"1","hello","extra"\n', 'record 0: expected two quoted columns'),
            (b'"1"\n', 'record 0: expected two quoted columns'),
            (b'1,"hello"\n', 'record 0: expected two quoted columns'),
            (b'"1",hello\n', 'record 0: expected two quoted columns'),
            (b'"1","hello\n', 'record 0: malformed CSV'),
            (b'"1","\xff"\n', 'Invalid UTF-8'),
            (self.basic + b'\n', 'record 2: expected two quoted columns'),
        ):
            with self.subTest(contents=contents), self.assertRaisesRegex(ValueError, error):
                self.load(self.make_archive([(panel.YELP_MEMBER, contents)]))

    def test_rejects_wrong_total_or_label_counts(self):
        for contents, error in (
            (b'"1","hello"\n', 'Expected 2 Yelp test rows; got 1'),
            (self.basic + b'"1","hello"\n', 'Expected 2 Yelp test rows; found extra records'),
            (b'"1","hello"\n"1","world"\n', 'Expected 1 Yelp test rows per label; got neg=2, pos=0'),
        ):
            with self.subTest(contents=contents), self.assertRaisesRegex(ValueError, error):
                self.load(self.make_archive([(panel.YELP_MEMBER, contents)]))

    def test_interruption_returns_no_partial_panel(self):
        with patch.object(Path, 'open', side_effect=AssertionError('archive opened')):
            self.assertIsNone(self.load('0' * 64, should_stop=lambda: True))
        digest = self.make_archive([(panel.YELP_MEMBER, self.basic)])
        with (patch.object(panel, '_BLOCK_SIZE', 1),
              patch.object(tarfile, 'open', side_effect=AssertionError('tar opened before hash finished'))):
            steps = iter((False, False, True))
            self.assertIsNone(self.load(digest, should_stop=lambda: next(steps)))
        with (patch.object(tarfile, 'open', wraps=tarfile.open) as opened,
              patch.object(tarfile.TarFile, 'extractfile', side_effect=AssertionError('payload opened'))):
            self.assertIsNone(self.load(digest, should_stop=lambda: opened.called))
            self.assertEqual(opened.call_count, 1)
        with patch.object(panel, 'normalize', wraps=panel.normalize) as normalize:
            self.assertIsNone(self.load(digest, should_stop=lambda: normalize.called))
            normalize.assert_called_once_with('hello')


if __name__ == '__main__':
    unittest.main()
