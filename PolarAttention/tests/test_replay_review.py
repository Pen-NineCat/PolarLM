"""Integer seed and rank recomputation fixtures for the independent D1 audit."""
from fractions import Fraction
from math import exp, log1p
from unittest import TestCase

from polarattn import replay_review


class ReplayReviewTest(TestCase):
    def test_ties_credit_half_with_zero_tie_to_negative(self):
        eps = log1p(exp(-1))
        # Four nonzero margins, three positive labels and two negative labels.
        endpoint = {'score_groups': [[-1., 1, 1], [0., 0, 1], [1., 2, 0]], 'correct': 4,
                    'auroc': 9/12, 'auroc_numerator': 9, 'auroc_denominator': 12,
                    'nll': (4*eps + 1 + log1p(1))/5}
        self.assertEqual(replay_review._rank_endpoint(endpoint, 5, (2, 3)), 4)
        with self.assertRaisesRegex(ValueError, 'rank or NLL'):
            replay_review._rank_endpoint({**endpoint, 'auroc_numerator': 10}, 5, (2, 3))

    def test_seed_contrast_exact_when_correct_count_change_is_constant(self):
        raw = [Fraction(1, 2) for _ in range(10)]
        expected = {'per_seed': [.05] * 10, 'mean': .05, 'sample_sd': 0., 'ci95': [.05, .05]}
        self.assertEqual(replay_review._paired(raw, 10, expected), {'mean_pp': 5., 'ci95_pp': [5., 5.]})
        with self.assertRaisesRegex(ValueError, 'paired t estimate'):
            replay_review._paired(raw, 10, {**expected, 'mean': 0.})
