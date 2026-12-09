"""Synthetic-only tests of the independent review boundary and arithmetic."""

from copy import deepcopy
from itertools import groupby
from math import exp, log
from statistics import mean
import unittest

from polarattn import dev_review, dev_stats


_ARMS = ('signed-pow2_l1', 'signed-max_gap2', 'signed-softmax', 'magnitude-pow2_l1',
         'magnitude-max_gap2', 'magnitude-softmax', 'binary-pow2_l1', 'binary-max_gap2', 'continuous-softmax')


def _reference_metrics(rows):
    labels = [row[1] for row in rows]
    predicted = [row[4] for row in rows]
    counts = [labels.count(0), labels.count(1)]
    class_correct = [sum(y == p == label for y, p in zip(labels, predicted)) for label in (0, 1)]
    correct, n = sum(class_correct), len(rows)
    ranked = sorted((b - a, y) for _, y, a, b, _ in rows)
    next_rank = 1
    positive_ranks = 0
    for _, group in groupby(ranked, lambda item: item[0]):
        group = list(group)
        midrank = next_rank + (len(group) - 1) / 2
        positive_ranks += midrank * sum(label for _, label in group)
        next_rank += len(group)
    n0, n1 = counts
    auc = (positive_ranks - n1 * (n1 + 1) / 2) / (n0 * n1) if n0 and n1 else None

    def log_sum_exp(label, a, b):
        high = max(a, b)
        return high - (a, b)[label] + log(exp(a - high) + exp(b - high))

    return {
        'n': n, 'correct': correct, 'accuracy': correct / n if n else None,
        'nll': mean(log_sum_exp(y, a, b) for _, y, a, b, _ in rows) if n else None,
        'auroc': auc, 'class_recall': [c / total if total else None for c, total in zip(class_correct, counts)],
        'positive_rate': sum(predicted) / n if n else None, 'positive': sum(predicted),
        'class_counts': counts, 'class_correct': class_correct,
    }


def _evidence(*, n_rows=6, omit=(), boundary=False):
    panel = {'rows': [[13 + 3 * j, j % 2, j in omit] for j in range(n_rows)]}
    keep = {row_id for row_id, _, overlap in panel['rows'] if not overlap}
    units = []
    full = {'counts': {str(seed): {} for seed in range(10)}}
    sensitivity = {'counts': {str(seed): {} for seed in range(10)}}
    for seed in range(10):
        for i, arm in enumerate(_ARMS):
            rows = []
            for j, (row_id, label, _) in enumerate(panel['rows']):
                if boundary:
                    prediction = label ^ (j == 0 and arm in ('magnitude-pow2_l1', 'signed-max_gap2'))
                    a, b = 0.0, 1.0 if prediction else -1.0
                else:
                    a = 1000.0 if j < 2 else 0.0
                    direction = 1 if (seed + i + j) % 3 else -1
                    b = a + direction * (0, 0, 1, 3, 1000, 1000)[j]
                rows.append([row_id, label, a, b, int(b > a)])
            full_counts = _reference_metrics(rows)
            unit_counts = dict(full_counts)
            # Optional raw metric counts are not necessary on every unit.
            if i % 2 == 0:
                for optional in ('class_counts', 'class_correct', 'positive'):
                    unit_counts.pop(optional)
            units.append({'binding': {'seed': seed, 'arm': arm}, 'rows': rows[::-1], 'counts': unit_counts})
            full['counts'][str(seed)][arm] = full_counts
            sensitivity['counts'][str(seed)][arm] = _reference_metrics([row for row in rows if row[0] in keep])
    for subset, n in ((full, n_rows), (sensitivity, len(keep))):
        subset['statistics'] = dev_stats.summarize({int(seed): {
            arm: cell['correct'] for arm, cell in by_arm.items()
        } for seed, by_arm in subset['counts'].items()}, n_rows=n) if n else None
    if keep:
        primary = sensitivity['statistics']['primary']
        del primary['family_confidence']
        for contrast in primary['comparisons'].values():
            del contrast['verdict']
    return units, panel, full, sensitivity


def _review(evidence):
    return dev_review.review(*evidence, t_critical=2.6850108468164553, delta_pp=.5)


class TestDevReview(unittest.TestCase):
    def test_metrics_and_paired_statistics_in_both_subsets(self):
        evidence = _evidence(omit=(4, 5))
        original = deepcopy(evidence)
        result = _review(evidence)
        self.assertEqual(evidence, original)
        self.assertEqual((result['status'], result['n_units'], result['n_overlap_rows']), ('verified', 90, 2))
        self.assertEqual(result['full']['n_rows'], 6)
        self.assertEqual(result['without_overlap']['n_rows'], 4)
        for name in ('qk_sign', 'signed_mapping'):
            self.assertIn('verdict', result['full']['primary'][name])
            self.assertNotIn('verdict', result['without_overlap']['primary'][name])
        self.assertEqual(result['full']['n_auxiliary_comparisons'], 13)

    def test_zero_margin_ties_and_extreme_equal_logits(self):
        # The tied positive/negative pair at score zero contributes half a win.
        evidence = _evidence(omit=(4, 5))
        units, _, full, sensitivity = evidence
        self.assertEqual(sensitivity['counts']['1']['signed-pow2_l1']['auroc'], .875)
        self.assertEqual(sensitivity['counts']['1']['signed-pow2_l1']['class_recall'], [1.0, .5])
        self.assertEqual([row[-1] for row in units[0]['rows'] if row[2] == row[3]], [0, 0])
        self.assertIsNotNone(full['counts']['0']['signed-pow2_l1']['nll'])
        _review(evidence)

    def test_empty_and_single_class_sensitivity(self):
        for omit, n, missing in ((tuple(range(6)), 0, [None, None]), ((1, 3, 5), 3, [None])):
            with self.subTest(omit=omit):
                evidence = _evidence(omit=omit)
                result = _review(evidence)
                self.assertEqual(result['without_overlap']['n_rows'], n)
                cell = evidence[3]['counts']['0']['signed-pow2_l1']
                self.assertIsNone(cell['auroc'])
                self.assertEqual([r for r in cell['class_recall'] if r is None], missing)
                if not n:
                    self.assertIsNone(result['without_overlap']['primary'])
                    self.assertIsNone(cell['nll'])

    def test_exact_touching_bounds_are_undetermined(self):
        result = _review(_evidence(n_rows=200, boundary=True))['full']['primary']
        self.assertEqual(result['qk_sign']['ci_pp'], [.5, .5])
        self.assertEqual(result['signed_mapping']['ci_pp'], [-.5, -.5])
        self.assertEqual({item['verdict'] for item in result.values()}, {'undetermined'})

    def test_bad_or_missing_claims_fail_closed(self):
        evidence = _evidence(omit=(4, 5))
        patches = (
            ((0, 0, 'rows', -1, 4), 1, 'prediction'),
            ((0, 0, 'rows', -1, 3), float('nan'), 'finite'),
            ((0, 0, 'rows', -1, 0), 16, 'repeated row'),
            ((0, 0, 'counts', 'accuracy'), .125, 'accuracy'),
            ((2, 'counts', '0', 'signed-pow2_l1', 'positive'), True, 'positive'),
            ((3, 'counts', '0', 'signed-pow2_l1', 'auroc'), .25, 'without_overlap.*auroc'),
            ((2, 'statistics', 'primary', 'comparisons', 'qk_sign', 'verdict'), 'fake', 'qk_sign.*verdict'),
            ((3, 'statistics', 'primary', 'comparisons', 'qk_sign', 'ci_pp', 1), 101, 'without_overlap.*ci_pp'),
            ((3, 'statistics', 'auxiliary', 'comparisons', 'mapping_by_polarity', 'terms', 'signed-max_gap2'),
             -1, 'without_overlap.*mapping_by_polarity.*terms'),
            ((2, 'statistics', 'auxiliary', 'continuous_anchor', 'mean_pp'), 999, 'continuous_anchor.*mean_pp'),
        )
        for path, replacement, pattern in patches:
            with self.subTest(path=path):
                altered = deepcopy(evidence)
                slot = altered
                for key in path[:-1]:
                    slot = slot[key]
                slot[path[-1]] = replacement
                with self.assertRaisesRegex(ValueError, pattern):
                    _review(altered)


if __name__ == '__main__':
    unittest.main()
