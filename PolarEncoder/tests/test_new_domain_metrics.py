"""Synthetic-only tests for the fixed-checkpoint, binary target-domain metrics."""

import json
import math
import statistics
import unittest

import numpy as np

from polarenc.new_domain_metrics import paired_gap_change, summarize_domain


def _pairs(mb, sb):
    return {seed: {'MB': mb, 'SB': sb} for seed in range(10)}


class DomainSummaryTests(unittest.TestCase):
    def test_original_argmax_actual_counts_rates_and_nll_on_unbalanced_panel(self):
        labels = [0, 1, 1, 0, 1, 1, 0, 1]
        mb = [2, 2, -1, -0.0, 0, -1.25, -4, -2]
        sb = [-1, 1, 1, 1, 1, 1, -1, 1]
        report = summarize_domain(labels, _pairs(mb, sb))
        self.assertEqual(report['n'], 8)
        self.assertEqual(report['label_counts'], {'0': 3, '1': 5})
        row = report['rows'][0]
        self.assertEqual(row['MB']['counts'],
                         dict(tp=1, tn=2, fp=1, fn=4, correct=3, predicted_positive=2))
        self.assertEqual(row['SB']['counts'],
                         dict(tp=5, tn=2, fp=1, fn=0, correct=7, predicted_positive=6))
        self.assertEqual(row['MB']['accuracy'], 3 / 8)
        self.assertEqual(row['MB']['balanced_accuracy'], (1 / 5 + 2 / 3) / 2)
        self.assertEqual(row['MB']['tpr'], 1 / 5)
        self.assertEqual(row['MB']['tnr'], 2 / 3)
        self.assertEqual(row['MB']['fpr'], 1 / 3)
        self.assertEqual(row['MB']['positive_rate'], 2 / 8)
        for arm, margins in [('MB', mb), ('SB', sb)]:
            nll = statistics.mean(math.log1p(math.exp(m if y == 0 else -m))
                                  for m, y in zip(margins, labels, strict=True))
            self.assertAlmostEqual(row[arm]['nll'], nll)
        mean_nll = report['default_and_auc']['nll']
        self.assertEqual(mean_nll['MB'], row['MB']['nll'])
        self.assertEqual(mean_nll['SB'], row['SB']['nll'])
        self.assertAlmostEqual(mean_nll['SB_minus_MB_nats']['mean'], row['SB']['nll'] - row['MB']['nll'])
        tp = report['counts']['tp']
        self.assertEqual([tp['MB'], tp['SB']], [1, 5])
        self.assertEqual(tp['SB_minus_MB_count']['ci95'], [4, 4])
        json.dumps(report, allow_nan=False)

    def test_roc_ties_interpolation_and_vertical_segment_are_not_default_decisions(self):
        # At FPR=10% the score-4 tie moves TP and FP together, then score 3 moves only TP.
        labels = [1, 0, 1, 1, 0] + [0] * 8 + [1]
        mb = [5, 4, 4, 3, 2] + [0] * 8 + [-1]
        sb = [0] * len(labels)
        report = summarize_domain(labels, _pairs(mb, sb))
        self.assertEqual(report['matched_fpr'], [.10, .20, .25, .30, .40])
        row = report['rows'][0]
        self.assertEqual(row['MB']['roc_auc'], 28.5 / 40)
        self.assertEqual(row['SB']['roc_auc'], .50)
        self.assertEqual(row['SB']['tpr'], 0)
        self.assertEqual(row['MB']['tpr_at_fpr'], [.75] * 5)
        self.assertEqual(row['SB']['tpr_at_fpr'], report['matched_fpr'])
        for fpr, entry in zip(report['matched_fpr'], report['tpr_at_matched_fpr'], strict=True):
            self.assertEqual(entry['fpr'], fpr)
            self.assertEqual(entry['MB'], .75)
            self.assertEqual(entry['SB'], fpr)
            self.assertAlmostEqual(entry['SB_minus_MB_pp']['mean'], 100 * (fpr - .75))
        self.assertAlmostEqual(report['default_and_auc']['roc_auc']['SB_minus_MB_pp']['mean'], -21.25)

    def test_exact_positive_miss_bands_and_all_positive_labels_as_denominator(self):
        below = lambda x: np.nextafter(x, -np.inf)
        labels = [1] * 9 + [0]
        mb = [1, 0, -0.0, -.5, below(-.5), -1, below(-1), -2, below(-2), -3]
        sb = [1] * 9 + [-3]
        report = summarize_domain(labels, _pairs(mb, sb))
        row = report['rows'][0]
        for radius, near, far in [('0.5', 3, 5), ('1.0', 5, 3), ('2.0', 7, 1)]:
            with self.subTest(radius=radius):
                self.assertEqual(row['MB']['counts']['fn'], near + far)
                self.assertEqual(row['MB']['positive_misses'][radius],
                                 dict(n_positive=9, near_count=near, far_count=far,
                                      near_rate=near / 9, far_rate=far / 9))
                self.assertEqual(row['SB']['positive_misses'][radius],
                                 dict(n_positive=9, near_count=0, far_count=0, near_rate=0, far_rate=0))
                entry = report['positive_misses'][radius]
                self.assertEqual(entry['n_positive'], 9)
                self.assertEqual(entry['near_rate']['MB'], near / 9)
                self.assertEqual(entry['near_rate']['SB'], 0)
                self.assertEqual(entry['near_rate']['SB_minus_MB_pp']['mean'], -100 * (near / 9))
                self.assertEqual(entry['far_count']['SB_minus_MB_count']['mean'], -far)

    def test_paired_t_interval_preserves_seed_identity_and_uses_unrounded_levels(self):
        desired = [0, .5, 1, 0, 0, 1, .5, 0, 1, .5]
        mb = [-1, -1, -1]
        sb_by_tpr = {0: mb, .5: [-1, 1, -1], 1: [-1, 1, 1]}
        pairs = {str(i): {'SB': sb_by_tpr[desired[i]], 'MB': mb} for i in reversed(range(10))}
        report = summarize_domain([0, 1, 1], pairs)
        self.assertEqual([row['seed'] for row in report['rows']], list(range(10)))
        tpr = report['default_and_auc']['tpr']
        self.assertEqual(tpr['MB'], 0)
        self.assertEqual(tpr['SB'], statistics.mean(desired))
        paired = tpr['SB_minus_MB_pp']
        differences = [x * 100 for x in desired]
        self.assertEqual(paired['by_seed'], differences)
        expected_mean = statistics.mean(differences)
        expected_half_width = 2.262 * statistics.stdev(differences) / math.sqrt(10)
        self.assertAlmostEqual(paired['ci95'][0], expected_mean - expected_half_width)
        self.assertAlmostEqual(paired['ci95'][1], expected_mean + expected_half_width)

    def test_invalid_seed_set_arm_margin_alignment_and_class_labels_are_rejected(self):
        labels = [0, 1]
        mb, sb = [-1, -1], [-1, 1]
        missing_seed = _pairs(mb, sb)
        missing_seed[10] = missing_seed.pop(9)
        extra_arm = _pairs(mb, sb)
        extra_arm[0]['other'] = mb
        duplicate_seed = {**_pairs(mb, sb), '0': {'MB': mb, 'SB': sb}}
        for inputs, message in ((missing_seed, 'ten seeds'), (duplicate_seed, 'ten seeds'),
                                (extra_arm, 'MB and SB'), (_pairs(mb, [0]), r'Seed 0 SB: .*aligned'),
                                (_pairs(mb, [0, np.inf]), r'Seed 0 SB: .*finite')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                summarize_domain(labels, inputs)
        for bad_labels, message in (([0, 2], 'binary'), ([1, 1], 'both label classes')):
            with self.subTest(labels=bad_labels), self.assertRaisesRegex(ValueError, message):
                summarize_domain(bad_labels, _pairs(mb, sb))


class PairedGapChangeTests(unittest.TestCase):
    def test_paired_difference_of_differences_accepts_saved_sst2_field_names(self):
        source = [dict(seed=i, MB={'tpr0': .25}, SB={'tpr0': .25 + i / 64}) for i in range(10)]
        target = [dict(seed=i, MB={'tpr': .50}, SB={'tpr': .50 + (9 - i) / 32}) for i in range(10)]
        got = paired_gap_change(target, source, 'tpr', source_get='tpr0')
        expected = [(18 - 3 * i) * 100 / 64 for i in range(10)]
        self.assertEqual(got['by_seed'], expected)
        self.assertEqual(got['mean'], statistics.mean(expected))
        half_width = 2.262 * statistics.stdev(expected) / math.sqrt(10)
        self.assertAlmostEqual(got['ci95'][0], got['mean'] - half_width)
        self.assertAlmostEqual(got['ci95'][1], got['mean'] + half_width)
        self.assertEqual(paired_gap_change(source, target, 'tpr0', source_get='tpr')['by_seed'],
                         [-x for x in expected])
        with self.assertRaisesRegex(ValueError, 'seed order'):
            paired_gap_change(target[::-1], source, 'tpr', source_get='tpr0')
        with self.assertRaisesRegex(ValueError, 'seed order'):
            paired_gap_change(target, source[:-1], 'tpr', source_get='tpr0')

    def test_callable_selector_compares_new_domains_and_supports_unscaled_units(self):
        labels = [0, 1]
        source = summarize_domain(labels, _pairs([0, 0], [0, 0]))['rows']
        target = summarize_domain(labels, _pairs([0, 0], [-1, 1]))['rows']
        got = paired_gap_change(target, source, lambda arm: arm['tpr_at_fpr'][0])
        self.assertEqual(got['by_seed'], [90.0] * 10)
        got = paired_gap_change(target, source, 'nll', scale=1)
        self.assertAlmostEqual(got['mean'], math.log1p(math.exp(-1)) - math.log(2))


if __name__ == '__main__':
    unittest.main()
