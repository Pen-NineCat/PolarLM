import unittest

import numpy as np

from polarenc.label_margin_diagnostic import GRID, _panels_summary, describe


class TestLabelMarginDiagnostic(unittest.TestCase):
    def test_bands_count_boundary_and_zero_exactly(self):
        values = [-3., -1., -.5, 0., 0., .5, 1., 3.]
        row, ecdf = describe(values)
        self.assertEqual(row['bands']['0.5'], [2, 3, 1, 2])
        self.assertEqual(row['bands']['1.0'], [1, 4, 2, 1])
        self.assertEqual(row['bands']['2.0'], [1, 4, 2, 1])
        self.assertEqual(ecdf[GRID == 0].item(), 5 / 8)
        self.assertEqual(row['quantiles'][2], 0.)
        self.assertTrue(np.all(np.diff(ecdf) >= 0))

    def test_error_sides_depend_on_true_label_and_changes_are_paired(self):
        left, _ = describe([-3., 0., .5, 3.])
        right, _ = describe([0., .5, 2., 3.])
        rows = [dict(sst2=dict(MB={'0': left, '1': left}, SB={'0': left, '1': left}),
                     yelp=dict(MB={'0': right, '1': right}, SB={'0': left, '1': left})) for _ in range(10)]
        result = _panels_summary(rows)
        self.assertEqual(result['1']['errors']['1.0']['near']['change_MB_minus_SB']['mean'], 0.)
        self.assertEqual(result['1']['errors']['1.0']['far']['change_MB_minus_SB']['mean'], -25.)
        self.assertEqual(result['0']['errors']['1.0']['far']['change_MB_minus_SB']['mean'], 25.)

    def test_rejects_unusable_label_stratum(self):
        for v in ([], [float('nan')], [0., np.inf], [[1.], [2.]]):
            with self.subTest(values=v), self.assertRaises(ValueError):
                describe(v)
