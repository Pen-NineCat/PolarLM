"""Small, offline CPU checks for SHD preprocessing and cache reuse."""

import gzip
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ptc_lif.shd_data import build_cache, load_cache, prepare_cache


class SHDDataTests(unittest.TestCase):
    def test_binning_duplicates_and_outside_window(self):
        cache = build_cache([
            ([0.0, 0.0, 0.0099, 0.01, 0.01, 0.29, np.nextafter(1.4, 0), 1.4, 2.1, -0.01],
             [0, 0, 0, 0, 699, 7, 699, 10, 11, 12]),
            ([1.4, -0.1], [0, 699]),
            ([], []),
        ], [3, 7, 8], kind='test')
        currents, labels = cache.batch([2, 0, 1, 0], 'cpu')
        self.assertEqual((cache.steps, cache.channels), (140, 700))
        self.assertEqual(cache.dropped_events, 5)
        self.assertEqual(currents.shape, (140, 4, 700))
        self.assertEqual(currents.dtype, torch.float32)
        self.assertEqual(labels.dtype, torch.long)
        self.assertEqual(labels.tolist(), [8, 3, 7, 3])
        self.assertEqual(currents.sum().item(), 10)
        for batch_slot in (1, 3):
            self.assertEqual(currents[:, batch_slot].nonzero().tolist(),
                             [[0, 0], [1, 0], [1, 699], [29, 7], [139, 699]])
        self.assertEqual(cache.batch([], 'cpu')[0].shape, (140, 0, 700))
        self.assertEqual(cache.batch([], 'cpu')[1].shape, (0,))

    def test_float32_edge_and_previous_value(self):
        edges = np.array([0.01, 1.4], dtype=np.float32)
        earlier = np.nextafter(edges, np.float32(0))
        cache = build_cache([(np.r_[earlier, edges], [1, 2, 3, 4])], [0], kind='test')
        currents, _ = cache.batch(range(1), torch.device('cpu'))
        self.assertEqual(currents[:, 0].nonzero().tolist(), [[0, 1], [1, 3], [139, 2]])
        self.assertEqual(cache.dropped_events, 1)

    def test_stratified_training_and_unsplit_test(self):
        labels = np.array([4, 9] * 20 + [12] * 40 + [16], dtype=np.int64)
        samples = [([], [])] * len(labels)
        first = build_cache(samples, labels, kind='train')
        again = build_cache(iter(samples), labels.tolist(), kind='train')
        for ids in (first.train_ids, first.val_ids):
            self.assertEqual(ids.dtype, np.int64)
            self.assertFalse(ids.flags.writeable)
        self.assertEqual(len(np.intersect1d(first.train_ids, first.val_ids)), 0)
        np.testing.assert_array_equal(np.union1d(first.train_ids, first.val_ids), np.arange(len(labels)))
        np.testing.assert_array_equal(first.train_ids, again.train_ids)
        np.testing.assert_array_equal(first.val_ids, again.val_ids)
        self.assertEqual(first.fingerprint, again.fingerprint)
        classes, counts = np.unique(labels[first.val_ids], return_counts=True)
        np.testing.assert_array_equal(classes, [4, 9, 12])
        np.testing.assert_array_equal(counts, [3, 3, 6])
        self.assertIn(len(labels) - 1, first.train_ids)

        test = build_cache(samples, labels, kind='test')
        for ids in (test.train_ids, test.val_ids):
            self.assertEqual(ids.dtype, np.int64)
            self.assertEqual(ids.shape, (0,))
        np.testing.assert_array_equal(test.labels, labels)
        self.assertNotEqual(test.fingerprint, first.fingerprint)

    def test_round_trip_compact_batches_and_safe_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'cache.bin'
            source = Path(directory) / 'missing.h5'
            samples = [([0.02], [8]), ([0.04], [23])]
            written = build_cache(samples, [1, 3], kind='test', output=output)
            self.assertEqual(len(written.fingerprint), 64)
            self.assertFalse(written.labels.flags.writeable)
            with np.load(output, allow_pickle=False) as archive:
                self.assertEqual(archive['packed'].dtype, np.uint8)
                self.assertEqual(archive['packed'].shape, (2, 140 * 700 // 8))
            with patch.dict(sys.modules, {'h5py': None}):
                read = load_cache(output)
                reused = prepare_cache(source, output, kind='test')
            changed = build_cache([([0.02], [9]), samples[1]], [1, 3], kind='test')
            self.assertNotEqual(changed.fingerprint, read.fingerprint)
            for loaded in (read, reused):
                self.assertEqual(loaded.kind, 'test')
                self.assertEqual(loaded.fingerprint, written.fingerprint)
                currents, labels = loaded.batch([1, 0, 1], 'cpu')
                self.assertEqual(labels.tolist(), [3, 1, 3])
                self.assertEqual(currents.nonzero().tolist(), [[2, 1, 8], [4, 0, 23], [4, 2, 23]])
            with self.assertRaisesRegex(ValueError, 'has kind'):
                prepare_cache(source, output, kind='train')
            with self.assertRaises(FileExistsError):
                build_cache(samples, [7, 7], kind='test', output=output)
            self.assertEqual(load_cache(output).fingerprint, written.fingerprint)
            self.assertEqual(list(Path(directory).iterdir()), [output])

    def test_publish_does_not_replace_destination_created_during_build(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'cache.npz'
            fsync = os.fsync

            def publish_competing_file(fd):
                fsync(fd)
                output.write_bytes(b'competing writer')

            with patch('ptc_lif.shd_data.os.fsync', side_effect=publish_competing_file):
                with self.assertRaises(FileExistsError):
                    build_cache([([], [])], [0], kind='test', output=output)
            self.assertEqual(output.read_bytes(), b'competing writer')
            self.assertEqual(list(Path(directory).iterdir()), [output])

    def test_invalid_data_missing_dependency_and_invalid_cache(self):
        for sample, reason in [(([0.2], [700]), '0-based'), (([0.2], [-1]), 'nonnegative'),
                               (([0.2], [0.5]), 'integer array'), (([0.2], []), 'same length'),
                               (([float('nan')], [0]), 'finite seconds')]:
            with self.subTest(sample=sample):
                with self.assertRaisesRegex(ValueError, reason):
                    build_cache([sample], [0], kind='test')
        with self.assertRaisesRegex(ValueError, 'sample count'):
            build_cache([], [0], kind='train')
        cache = build_cache([([], [])], [0], kind='train')
        with self.assertRaises(IndexError):
            cache.batch([1], 'cpu')
        with self.assertRaisesRegex(ValueError, 'batch IDs'):
            cache.batch([-1], 'cpu')

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'local.h5'
            output = Path(directory) / 'cache.npz'
            with self.assertRaisesRegex(FileNotFoundError, 'Local SHD source'):
                prepare_cache(source, output, kind='train')
            with self.assertRaisesRegex(ValueError, r'local \.h5 or \.h5\.gz'):
                prepare_cache(source.with_suffix('.txt'), output, kind='train')
            source.touch()
            with patch.dict(sys.modules, {'h5py': None}):
                with self.assertRaisesRegex(ImportError, 'requires optional h5py'):
                    prepare_cache(source, output, kind='train')
            self.assertFalse(output.exists())
            output.write_bytes(b'not an NPZ')
            with self.assertRaisesRegex(ValueError, 'Invalid SHD cache'):
                prepare_cache(source, output, kind='train')
            self.assertEqual(output.read_bytes(), b'not an NPZ')

    def test_content_fingerprint_is_checked_on_load(self):
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / 'valid.npz'
            modified = Path(directory) / 'modified.npz'
            build_cache([([0.02], [8])], [1], kind='test', output=original)
            with np.load(original, allow_pickle=False) as archive:
                contents = dict(archive.items())
            contents['packed'][0, 0] ^= 1
            np.savez(modified, **contents)
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                load_cache(modified)

    @unittest.skipUnless(find_spec('h5py') is not None, 'optional h5py unavailable')
    def test_read_local_h5_and_gzip_with_official_layout(self):
        import h5py

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'shd_test.h5'
            with h5py.File(source, 'w') as h5:
                spikes = h5.create_group('spikes')
                times = spikes.create_dataset('times', (2,), dtype=h5py.vlen_dtype(np.float64))
                units = spikes.create_dataset('units', (2,), dtype=h5py.vlen_dtype(np.int32))
                times[0], units[0] = np.array([0.02, 1.4]), np.array([699, 13], dtype=np.int32)
                times[1], units[1] = np.array([0.01]), np.array([0], dtype=np.int32)
                h5.create_dataset('labels', data=np.array([19, 0], dtype=np.uint8))
            compressed = source.with_suffix('.h5.gz')
            with source.open('rb') as raw, gzip.open(compressed, 'wb') as zipped:
                shutil.copyfileobj(raw, zipped)
            a = prepare_cache(source, Path(directory) / 'raw.npz', kind='test')
            b = prepare_cache(compressed, Path(directory) / 'gzip.npz', kind='test')
            self.assertEqual(a.fingerprint, b.fingerprint)
            self.assertEqual(a.dropped_events, 1)
            currents, labels = b.batch(range(len(b.labels)), 'cpu')
            self.assertEqual(currents.nonzero().tolist(), [[1, 1, 0], [2, 0, 699]])
            self.assertEqual(labels.tolist(), [19, 0])


if __name__ == '__main__':
    unittest.main()
