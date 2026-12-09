import unittest

import numpy as np

from polarenc.sst2_threshold_diagnostic import DEFAULT, compare_domains, model_row, verify_decisions
from polarenc.yelp_threshold_diagnostic import ARMS, FPR


class TestSST2ThresholdDiagnostic(unittest.TestCase):
    def test_argmax_reproduction_requires_every_row_and_zero_goes_negative(self):
        recorded = {'samples': [{'prediction': 0}, {'prediction': 0}, {'prediction': 1}]}
        np.testing.assert_array_equal(verify_decisions([-1, 0, 1], [0, 0, 1], recorded), [-1, 0, 1])
        for invalid in ([1, 0, -1], [-1, 0], [-1, 0, float('inf')]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                verify_decisions(invalid, [0, 0, 1], recorded)

    def test_operating_point_on_imbalanced_panel(self):
        row, _ = model_row(np.array([-1., 0., .1, .2, .3]), np.array([0, 1, 0, 1, 1]))
        self.assertEqual(row['auc'], 5 / 6)
        self.assertEqual(row['tpr0'], 2 / 3)
        self.assertEqual(row['tnr0'], .5)
        self.assertEqual(row['fpr0'], .5)
        self.assertEqual(row['positive_rate0'], .6)
        self.assertEqual(row['accuracy'], .6)

    def test_domain_gap_is_paired_within_seed_and_rejects_reordered_seeds(self):
        def model(value):
            return dict.fromkeys(DEFAULT, value) | dict(tpr_at_fpr=[value] * len(FPR),
                                                         tpr_at_default_fpr=dict.fromkeys(ARMS, value))

        a = [dict(seed=i, SB=model(i / 16), MB=model(0)) for i in range(10)]
        b = [dict(seed=i, SB=model(i / 16 + 1 / 16), MB=model(0)) for i in range(10)]
        result = compare_domains(a, b)
        self.assertEqual(result['default_and_auc']['auc']['yelp_minus_sst2_gap_pp']['by_seed'], [6.25] * 10)
        self.assertEqual(result['tpr_at_matched_fpr'][0]['yelp_minus_sst2_gap_pp']['sd'], 0)
        with self.assertRaises(ValueError):
            compare_domains(a, b[::-1])
