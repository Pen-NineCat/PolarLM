import unittest

import numpy as np

from polarenc.yelp_threshold_diagnostic import roc_counts


class TestYelpThresholdDiagnostic(unittest.TestCase):
    def test_exact_ties_move_together_and_get_half_credit(self):
        fp, tp = roc_counts(np.array([3., 2., 2., -1.]), np.array([True, False, True, False]))
        np.testing.assert_array_equal(fp, [0, 0, 1, 2])
        np.testing.assert_array_equal(tp, [0, 1, 2, 2])
        self.assertEqual(np.sum(np.diff(fp) * (tp[1:] + tp[:-1])) / 8, .875)
        np.testing.assert_array_equal(np.interp([0., .25, .50], fp / 2, tp / 2), [.5, .75, 1.])

    def test_constant_margin_has_no_ranking_information(self):
        fp, tp = roc_counts(np.zeros(4), np.array([False, True, True, False]))
        np.testing.assert_array_equal(fp, [0, 2])
        np.testing.assert_array_equal(tp, [0, 2])
        self.assertEqual(np.interp(.25, fp / 2, tp / 2), .25)

    def test_bad_inputs_are_rejected(self):
        for scores, positive in (([0., float('nan')], [True, False]), ([0., 1.], [True, True]),
                                 ([0., 1.], [True]), ([[0., 1.]], [[True, False]])):
            with self.subTest(scores=scores, positive=positive), self.assertRaises(ValueError):
                roc_counts(np.array(scores), np.array(positive))
