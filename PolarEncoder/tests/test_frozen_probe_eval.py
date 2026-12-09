"""Frozen-probe evaluator tests: synthetic tarballs and in-memory CPU panels only."""

from dataclasses import replace
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from polarenc import frozen_probe_eval as probe
from polarenc.data import DataSplit


def panel(n=10):
    return DataSplit(
        ids=torch.arange(100, 100 + 2 * n, 2),
        tokens=torch.stack((torch.arange(2, 2 + n), torch.zeros(n, dtype=torch.long)), dim=1),
        mask=torch.tensor([[True, False]] * n),
        labels=torch.arange(n) % 2,
    )


def score_fixture(split, correctness):
    labels = split.labels.tolist()
    n, correct = len(labels), sum(correctness)
    return {'n': n, 'correct': correct, 'accuracy': correct / n, 'nll': .75,
            'ids': split.ids.tolist(), 'correctness': correctness,
            'predictions': [y if ok else 1 - y for y, ok in zip(labels, correctness, strict=True)]}


def constant_cells(split, **counts):
    n = len(split.ids)
    return {seed: {arm: score_fixture(split, [True] * k + [False] * (n - k))
                   for arm, k in counts.items()}
            for seed in range(10)}


class ArchiveTests(unittest.TestCase):
    vocab = {'<pad>': 0, '<unk>': 1, 'bäd': 2, 'film': 3}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.archive = Path(tmp.name) / 'fixture.tar.gz'

    def write_archive(self, entries):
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
        return hashlib.md5(self.archive.read_bytes(), usedforsecurity=False).hexdigest()

    def load(self, entries, *, label_size=2, should_stop=lambda: False):
        digest = self.write_archive(entries)
        with patch.object(probe, 'IMDB_ARCHIVE_MD5', digest), patch.object(probe, 'IMDB_PER_LABEL', label_size):
            return probe.load_imdb(self.archive, self.vocab, should_stop=should_stop)

    def test_full_panel_exact_paths_order_truncation_and_diagnostics(self):
        reviews = [
            ('aclImdb/test/pos/1_10.txt', b'<Br />'),
            ('aclImdb/train/neg/0_2.txt', b'\xff'),
            ('aclImdb/test/neg/sub/1_2.txt', b'\xff'),
            ('prefix/aclImdb/test/neg/1_2.txt', b'\xff'),
            ('./aclImdb/test/neg/1_2.txt', b'\xff'),
            ('aclImdb/test/../test/neg/1_2.txt', b'\xff'),
            ('aclImdb/test/unsup/0_0.txt', b'\xff'),
            ('aclImdb/test/neg/001_2.txt', b'\xff'),
            ('aclImdb/test/neg/1_2.txt.bak', b'\xff'),
            ('aclImdb/test/neg/1_4.txt', b'film ' * 64 + b'stranger'),
            ('aclImdb/test/pos/0_7.txt', 'BÄD<BR/>film<BR>stranger'.encode('utf-8')),
            ('aclImdb/test/neg/0_2.txt', 'BÄD<br />film<br/>stranger'.encode('utf-8')),
        ]
        with patch.object(tarfile.TarFile, 'extract', side_effect=AssertionError('disk extraction')), \
                patch.object(tarfile.TarFile, 'extractall', side_effect=AssertionError('disk extraction')):
            split, metadata = self.load(reviews)
        self.assertEqual(list(self.archive.parent.iterdir()), [self.archive])
        self.assertEqual(split.ids.tolist(), [0, 1, 2, 3])
        self.assertEqual(split.labels.tolist(), [0, 0, 1, 1])
        self.assertEqual(split.tokens.shape, (4, 64))
        self.assertEqual(split.tokens[0, :5].tolist(), [2, 3, 1, 0, 0])
        self.assertTrue(torch.equal(split.tokens[0], split.tokens[2]))  # no deduplication
        self.assertEqual(split.tokens[1].tolist(), [3] * 64)
        self.assertEqual(split.tokens[3, :2].tolist(), [1, 0])
        self.assertEqual(split.mask.sum(dim=1).tolist(), [3, 64, 3, 1])
        self.assertEqual(metadata['label_counts'], {'0': 2, '1': 2})
        self.assertEqual(metadata['length'], {'min': 1, 'max': 64, 'mean': 71 / 4,
                                              'histogram': {'1': 1, '3': 2, '64': 1}})
        for key, expected in {'raw_tokens': 71, 'valid_tokens': 71, 'pad_tokens': 185,
                              'truncated_rows': 1, 'truncated_tokens': 1, 'empty_rows': 1,
                              'unknown_tokens': 3, 'oov_tokens': 2, 'unknown_token_rate': 3 / 71,
                              'rows_with_unknown': 3, 'all_unknown_rows': 1}.items():
            self.assertEqual(metadata[key], expected, key)
        json.dumps(metadata, allow_nan=False)
        reversed_split, _ = self.load(list(reversed(reviews)))
        for field in ('ids', 'labels', 'tokens', 'mask'):
            self.assertTrue(torch.equal(getattr(reversed_split, field), getattr(split, field)))

    def test_generated_release_cardinality_with_only_digest_overridden(self):
        digest = self.write_archive(
            (f'aclImdb/test/{label}/{index}_{rating}.txt', b'film')
            for label, rating in (('pos', 10), ('neg', 1))
            for index in range(12_499, -1, -1)
        )
        with patch.object(probe, 'IMDB_ARCHIVE_MD5', digest):
            split, metadata = probe.load_imdb(self.archive, self.vocab)
        self.assertEqual(metadata['n'], 25_000)
        self.assertEqual(metadata['archive_md5'], digest)
        self.assertEqual(metadata['archive_sha256'], hashlib.sha256(self.archive.read_bytes()).hexdigest())
        self.assertEqual(metadata['label_counts'], {'0': 12_500, '1': 12_500})
        self.assertEqual(split.ids.tolist(), list(range(25_000)))
        self.assertEqual(split.labels.tolist(), [0] * 12_500 + [1] * 12_500)
        self.assertEqual(split.tokens.shape, (25_000, 64))

    def test_rejects_wrong_digest_before_tar_is_opened(self):
        self.write_archive([])
        with patch.object(tarfile, 'open', side_effect=AssertionError('unverified tar read')):
            with self.assertRaisesRegex(ValueError, 'MD5 mismatch'):
                probe.load_imdb(self.archive, self.vocab)

    def test_rejects_duplicate_members_and_numeric_ids(self):
        for first, second, error in (
            ('aclImdb/test/neg/0_2.txt', 'aclImdb/test/neg/0_2.txt', 'Duplicate.*archive member'),
            ('aclImdb/train/neg/0_2.txt', 'aclImdb/train/neg/0_2.txt', 'Duplicate.*archive member'),
            ('aclImdb/test/neg/0_2.txt', 'aclImdb/test/neg/0_3.txt', 'Duplicate.*test ID'),
        ):
            with self.subTest(first=first, second=second), self.assertRaisesRegex(ValueError, error):
                self.load([(first, b'film'), (second, b'film')])

    def test_rejects_wrong_counts_and_bad_test_members(self):
        for member, error in (
            (('aclImdb/test/neg/0_2.txt', b'film'), '12,500.*per label'),
            (('aclImdb/test/neg/12500_2.txt', b'film'), 'index out of range'),
            (('aclImdb/test/neg/0_2.txt', b'\xff'), 'Invalid UTF-8'),
            (('aclImdb/test/neg/0_2.txt', None), 'not a regular file'),
        ):
            with self.subTest(member=member), self.assertRaisesRegex(ValueError, error):
                self.load([member], label_size=probe.IMDB_PER_LABEL)

    def test_interrupts_before_open_during_hash_and_between_members(self):
        with patch.object(Path, 'open', side_effect=AssertionError('opened before stop')):
            self.assertIsNone(probe.load_imdb(self.archive, self.vocab, should_stop=lambda: True))
        self.write_archive([])
        with patch.object(probe, '_BLOCK_SIZE', 1), \
                patch.object(tarfile, 'open', wraps=tarfile.open) as tar_open:
            steps = iter([False, False, True])
            self.assertIsNone(probe.load_imdb(self.archive, self.vocab, should_stop=lambda: next(steps)))
            tar_open.assert_not_called()
        entries = [('aclImdb/test/neg/0_2.txt', b'film'), ('aclImdb/test/pos/0_9.txt', b'film')]
        with patch.object(probe, 'normalize', wraps=probe.normalize) as normalizer:
            self.assertIsNone(self.load(entries, label_size=1, should_stop=lambda: normalizer.called))
            normalizer.assert_called_once()


class ScoreTests(unittest.TestCase):
    def test_outputs_alignment_eval_and_nll_under_multiple_batch_sizes(self):
        split = panel(3)
        testcase = self

        class FixedModel(nn.Module):
            def forward(self, tokens, mask):
                testcase.assertFalse(self.training)
                testcase.assertTrue(torch.is_inference_mode_enabled())
                testcase.assertTrue(torch.equal(mask, tokens.ne(0)))
                table = torch.tensor([[1., 1.], [0., 2.], [0., 2.]])
                return table[tokens[:, 0] - 2], torch.zeros(())

        result = probe.score_model(FixedModel(), split, 2, 'cpu')
        self.assertEqual(result, probe.score_model(FixedModel(), split, 3, torch.device('cpu')))
        self.assertEqual(result['n'], 3)
        self.assertEqual(result['correct'], 2)
        self.assertEqual(result['accuracy'], 2 / 3)
        self.assertEqual(result['ids'], [100, 102, 104])
        self.assertEqual(result['predictions'], [0, 1, 1])
        self.assertEqual(result['correctness'], [True, True, False])
        expected = (math.log(2) + 2 * math.log1p(math.exp(-2)) + 2) / 3
        self.assertAlmostEqual(result['nll'], expected)
        json.dumps(result, allow_nan=False)

    def test_nonfinite_or_malformed_logits_fail(self):
        split = panel(3)
        for logits, error, message in (
            (torch.zeros(3, 3), ValueError, 'two floating-point logits'),
            (torch.zeros(3, 2, dtype=torch.long), ValueError, 'two floating-point logits'),
            (torch.full((3, 2), float('nan')), FloatingPointError, 'Nonfinite evaluation logits'),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(error, message):
                probe.score_model(lambda *_: logits, split, 3, 'cpu')

    def test_interrupt_never_returns_partial_results(self):
        split = panel(3)
        model = lambda x, _: torch.zeros(len(x), 2)
        for batch_size in (1, 3):
            with self.subTest(batch_size=batch_size):
                steps = iter([False, False, True])
                counted = Mock(side_effect=model)
                self.assertIsNone(probe.score_model(counted, split, batch_size, 'cpu', lambda: next(steps)))
                counted.assert_called_once()
        with self.assertRaisesRegex(ValueError, 'batch_size'):
            probe.score_model(model, split, 0, 'cpu')


class SummaryTests(unittest.TestCase):
    def test_paired_t_and_exact_seed_counts_and_discordance(self):
        split = panel(10)
        cells = constant_cells(split, signed=8, abs=7, mb=6)
        for seed in cells:
            signed = 8 + seed % 2
            cells[seed]['signed'] = score_fixture(split, [True] * signed + [False] * (10 - signed))
            cells[seed]['abs'] = score_fixture(split, [False] * 3 + [True] * 7)
        report = probe.summarize_probe(dict(reversed(list(cells.items()))), split)
        primary = report['primary']
        self.assertEqual(report['seeds'], list(range(10)))
        self.assertEqual(report['n'], 10)
        self.assertEqual(report['label_counts'], {'0': 5, '1': 5})
        self.assertEqual(report['length']['histogram'], {'1': 10})
        self.assertEqual(report['t_df'], 9)
        self.assertEqual(report['mean_accuracy'], {'signed': .85, 'abs': .70, 'mb': .60})
        self.assertEqual(report['correct_by_seed']['0'], {'signed': 8, 'abs': 7, 'mb': 6})
        self.assertEqual(report['correct_by_seed']['1'], {'signed': 9, 'abs': 7, 'mb': 6})
        self.assertEqual(report['per_seed']['1']['signed']['correct_by_label'], {'0': 5, '1': 4})
        self.assertEqual(primary['differences_pp'], [10., 20.] * 5)
        self.assertEqual(primary['mean_pp'], 15.)
        self.assertAlmostEqual(primary['sample_sd_pp'], math.sqrt(250 / 9))
        self.assertAlmostEqual(primary['ci95_pp'][0], 15 - 2.2621571628540993 * (5 / 3))
        self.assertAlmostEqual(primary['ci95_pp'][1], 15 + 2.2621571628540993 * (5 / 3))
        self.assertEqual(primary['discordance_by_seed']['0'],
                         {'lhs_only': 3, 'rhs_only': 2, 'both_correct': 5, 'both_wrong': 0})
        self.assertEqual(primary['discordance_by_seed']['1'],
                         {'lhs_only': 3, 'rhs_only': 1, 'both_correct': 6, 'both_wrong': 0})
        self.assertEqual(primary['interval_decision'], 'practical_advantage')
        self.assertEqual(report['qualified_primary_decision'], 'practical_advantage')
        self.assertEqual(report['auxiliary']['abs_minus_mb']['ci95_pp'], [10., 10.])
        self.assertEqual(report['auxiliary']['signed_minus_mb']['mean_pp'], 25.)
        self.assertNotIn('interval_decision', report['auxiliary']['signed_minus_mb'])
        json.dumps(report, allow_nan=False)

    def test_symmetric_boundaries_and_separate_accuracy_adequacy(self):
        split = panel(200)
        for signed, abs_, mb, interval, below_floor in (
            (122, 120, 120, 'practical_advantage', []),
            (120, 122, 120, 'reverse_advantage', []),
            (120, 120, 120, 'approximately_equivalent', []),
            (121, 120, 120, 'inconclusive', []),
            (120, 121, 120, 'inconclusive', []),
            (119, 119, 120, 'approximately_equivalent', ['signed']),
            (120, 120, 119, 'approximately_equivalent', ['mb']),
        ):
            with self.subTest(signed=signed, abs=abs_, mb=mb):
                cells = constant_cells(split, signed=signed, abs=abs_, mb=mb)
                report = probe.summarize_probe(cells, split)
                self.assertEqual(report['primary']['interval_decision'], interval)
                self.assertEqual(report['adequacy'], {'threshold': .60, 'adequate': not below_floor,
                                                       'below_threshold_arms': below_floor})
                self.assertEqual(report['qualified_primary_decision'],
                                 'not_interpretable_below_accuracy_floor' if below_floor else interval)

    def test_rejects_incomplete_seeds_and_misaligned_results(self):
        split = panel()
        for field, wrong, message in (
            ('ids', list(reversed(split.ids.tolist())), 'IDs must match'),
            ('n', 9, 'evaluation count'),
            ('correct', 0, 'correct count'),
            ('correctness', [True] * 10, 'per-item correctness'),
            ('predictions', [True] * 10, 'binary prediction'),
            ('accuracy', .4, 'invalid accuracy or NLL'),
            ('nll', float('nan'), 'invalid accuracy or NLL'),
        ):
            with self.subTest(field=field):
                cells = constant_cells(split, signed=8, abs=8, mb=8)
                cells[9]['abs'][field] = wrong
                with self.assertRaisesRegex(ValueError, message):
                    probe.summarize_probe(cells, split)
        cells = constant_cells(split, signed=8, abs=8, mb=8)
        with self.assertRaisesRegex(ValueError, 'unique integers'):
            probe.summarize_probe(cells, replace(split, ids=torch.zeros(10, dtype=torch.long)))
        with self.assertRaisesRegex(ValueError, 'DataSplit labels'):
            probe.summarize_probe(cells, replace(split, labels=torch.full((10,), 2)))
        del cells[0]['mb']
        with self.assertRaisesRegex(ValueError, 'exactly signed, abs and mb'):
            probe.summarize_probe(cells, split)
        del cells[0]
        with self.assertRaisesRegex(ValueError, 'exactly 10'):
            probe.summarize_probe(cells, split)


if __name__ == '__main__':
    unittest.main()
