"""Only synthetic tarballs; never open the actual IMDb archive in tests."""

import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from polarenc import frozen_probe_long_panel as panel
from polarenc.data import DataSplit


class LongPanelTests(unittest.TestCase):
    vocab = {'<pad>': 0, '<unk>': 1, 'bäd': 2, 'film': 3}

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.archive = Path(tmp.name) / 'synthetic.tar.gz'

    def make_archive(self, entries):
        with tarfile.open(self.archive, 'w:gz') as package:
            for name, data in entries:
                entry = tarfile.TarInfo(name)
                if data is None:
                    entry.type = tarfile.SYMTYPE
                    entry.linkname = 'aclImdb/test/neg/0_2.txt'
                    package.addfile(entry)
                else:
                    entry.size = len(data)
                    package.addfile(entry, io.BytesIO(data))
        return hashlib.sha256(self.archive.read_bytes()).hexdigest()

    def load(self, digest, *, per_label=2, **kwargs):
        with patch.object(panel, 'IMDB_PER_LABEL', per_label):
            return panel.load_long_panel(self.archive, self.vocab, expected_sha256=digest, **kwargs)

    def test_exact_streamed_panel_and_pe4_diagnostics(self):
        recognized = [
            ('aclImdb/train/pos/1_10.txt', b'<Br />'),
            ('aclImdb/train/neg/1_4.txt', b'film ' * 64 + b'stranger'),
            ('aclImdb/train/pos/0_7.txt', 'BÄD<BR/>film<BR>stranger'.encode('utf-8')),
            ('aclImdb/train/neg/0_2.txt', 'BÄD<br />film<br/>stranger'.encode('utf-8')),
        ]
        ignored = [(name, b'\xff') for name in (
            'aclImdb/test/neg/0_2.txt', 'aclImdb/test/pos/0_7.txt',
            'aclImdb/train/unsup/0_0.txt', 'aclImdb/train/unsup/0_7.txt', 'aclImdb/train/urls_pos.txt',
            './aclImdb/train/neg/1_2.txt', 'prefix/aclImdb/train/neg/1_2.txt',
            'aclImdb/train/neg/sub/1_2.txt', 'aclImdb/train/neg/01_2.txt',
            'aclImdb/train/neg/1_2.txt.bak',
        )]
        entries = recognized[:1] + ignored + recognized[1:]
        digest = self.make_archive(entries)
        handles, opened = [], []
        path_open, tar_open, extractfile = Path.open, tarfile.open, tarfile.TarFile.extractfile

        def open_archive(path, mode):
            self.assertEqual(path, self.archive)
            self.assertEqual(mode, 'rb')
            handle = path_open(path, mode)
            handles.append(handle)
            return handle

        def open_tar(*, fileobj, mode):
            self.assertIs(fileobj, handles[0])
            self.assertEqual(fileobj.tell(), 0)
            self.assertEqual(mode, 'r|gz')
            return tar_open(fileobj=fileobj, mode=mode)

        def open_payload(package, member):
            opened.append(member.name)
            return extractfile(package, member)

        with (patch.object(Path, 'open', open_archive), patch.object(tarfile, 'open', open_tar),
              patch.object(tarfile.TarFile, 'extractfile', open_payload),
              patch.object(tarfile.TarFile, 'extract', side_effect=AssertionError('disk extraction')),
              patch.object(tarfile.TarFile, 'extractall', side_effect=AssertionError('disk extraction'))):
            split, metadata = self.load(digest)
        self.assertEqual(len(handles), 1)
        self.assertTrue(handles[0].closed)
        self.assertEqual(opened, [name for name, _ in recognized])
        self.assertEqual(list(self.archive.parent.iterdir()), [self.archive])
        self.assertIsInstance(split, DataSplit)
        self.assertEqual(split.ids.tolist(), [0, 1, 2, 3])
        self.assertEqual(split.labels.tolist(), [0, 0, 1, 1])
        self.assertEqual(split.mask.dtype, torch.bool)
        self.assertEqual(split.mask.sum(dim=1).tolist(), [3, 64, 3, 1])
        self.assertTrue(torch.equal(split.mask, split.tokens != 0))
        self.assertEqual(split.tokens.shape, (4, 64))
        self.assertEqual(split.tokens.dtype, torch.long)
        self.assertEqual(split.tokens.device.type, 'cpu')
        self.assertEqual(split.tokens[0].tolist(), [2, 3, 1] + [0] * 61)
        self.assertEqual(split.tokens[1].tolist(), [3] * 64)
        self.assertTrue(torch.equal(split.tokens[0], split.tokens[2]))
        self.assertEqual(split.tokens[3].tolist(), [1] + [0] * 63)
        self.assertEqual(metadata['archive_sha256'], digest)
        self.assertEqual(metadata['panel'], 'aclImdb/train/{neg,pos}')
        self.assertEqual(metadata['max_len'], 64)
        self.assertEqual(metadata['n'], 4)
        self.assertEqual(metadata['label_counts'], {'0': 2, '1': 2})
        self.assertEqual(metadata['length'], {'min': 1, 'max': 64, 'mean': 71 / 4,
                                              'histogram': {'1': 1, '3': 2, '64': 1}})
        for key, expected in {'raw_tokens': 71, 'truncated_tokens': 1, 'truncated_rows': 1, 'empty_rows': 1,
                              'oov_tokens': 2, 'valid_tokens': 71, 'pad_tokens': 185, 'unknown_tokens': 3,
                              'unknown_token_rate': 3 / 71, 'rows_with_unknown': 3, 'all_unknown_rows': 1}.items():
            self.assertEqual(metadata[key], expected, key)
        json.dumps(metadata, allow_nan=False)
        other, _ = self.load(self.make_archive(reversed(entries)))
        for field in ('ids', 'tokens', 'mask', 'labels'):
            self.assertTrue(torch.equal(getattr(split, field), getattr(other, field)))

    def test_wrong_digest_stops_before_any_tar_open(self):
        digest = self.make_archive([('aclImdb/train/neg/0_2.txt', b'film')])
        with self.archive.open('ab') as handle:
            handle.write(b'changed archive bytes')
        with (patch.object(tarfile, 'open', side_effect=AssertionError('unverified tar opened')),
              self.assertRaisesRegex(ValueError, 'SHA-256 mismatch')):
            self.load(digest)

    def test_duplicate_path_and_numeric_id_are_both_rejected(self):
        first = 'aclImdb/train/neg/0_2.txt'
        for second in (first, 'aclImdb/train/neg/0_3.txt'):
            with self.subTest(second=second):
                digest = self.make_archive([(first, b'film'), (second, b'film')])
                with self.assertRaisesRegex(ValueError, 'Duplicate.*panel ID 0'):
                    self.load(digest)

    def test_bad_target_members_are_rejected(self):
        for name, data, error in (
            ('aclImdb/train/neg/0_2.txt', None, 'not a regular file'),
            ('aclImdb/train/neg/0_2.txt', b'\xff', 'Invalid UTF-8'),
            ('aclImdb/train/neg/2_2.txt', b'film', 'index out of range'),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.load(self.make_archive([(name, data)]))

    def test_gap_cannot_be_filled_by_test_or_unlabeled_members(self):
        digest = self.make_archive([
            ('aclImdb/train/neg/1_2.txt', b'film'),
            ('aclImdb/train/pos/0_7.txt', b'film'),
            ('aclImdb/train/pos/1_8.txt', b'film'),
            ('aclImdb/test/neg/0_2.txt', b'film'),
            ('aclImdb/train/unsup/0_0.txt', b'film'),
        ])
        with self.assertRaisesRegex(ValueError, 'files per label; got neg=1, pos=2'):
            self.load(digest)

    def test_stop_before_open_during_hash_and_during_parsing(self):
        with patch.object(Path, 'open', side_effect=AssertionError('opened before stop')):
            self.assertIsNone(self.load('0' * 64, should_stop=lambda: True))
        digest = self.make_archive([('aclImdb/train/neg/0_2.txt', b'film'),
                                    ('aclImdb/train/pos/0_7.txt', b'film')])
        with (patch.object(panel, '_BLOCK_SIZE', 1),
              patch.object(tarfile, 'open', side_effect=AssertionError('started tar traversal'))):
            steps = iter([False, False, True])
            self.assertIsNone(self.load(digest, should_stop=lambda: next(steps)))
        with patch.object(panel, 'normalize', wraps=panel.normalize) as normalize:
            self.assertIsNone(self.load(digest, per_label=1, should_stop=lambda: normalize.called))
            normalize.assert_called_once_with('film')
        reads = []
        read = tarfile.ExFileObject.read

        def count_read(review, size):
            reads.append(size)
            return read(review, size)

        with (patch.object(tarfile.ExFileObject, 'read', count_read),
              patch.object(panel, '_BLOCK_SIZE', 2),
              patch.object(panel, 'normalize', side_effect=AssertionError('decoded partial member'))):
            self.assertIsNone(self.load(digest, per_label=1, should_stop=lambda: bool(reads)))
            self.assertEqual(reads, [2])


if __name__ == '__main__':
    unittest.main()
