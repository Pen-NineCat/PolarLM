"""Synthetic-only unit tests for Yelp metric primitives."""

import json
import math
import unittest

import numpy as np

from polarenc.yelp_metrics import metrics, paired_contrast


class MarginMetricsTests(unittest.TestCase):
    def test_zero_predicts_negative_and_equal_score_pairs_get_half_credit(self):
        margins = np.array([0.0, 2.0, -1.0, -0.0, 2.0, -3.0])
        labels = np.array([0, 1, 1, 1, 0, 0])
        result = metrics(margins, labels)

        self.assertEqual(result["correct"], 3)
        self.assertEqual(result["n"], 6)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["correct_by_label"], {"0": 2, "1": 1})
        self.assertEqual(result["predicted_positive"], 2)
        self.assertEqual(result["roc_auc"], 5 / 9)
        self.assertEqual(metrics(margins[::-1], labels[::-1])["roc_auc"], result["roc_auc"])
        json.dumps(result, allow_nan=False)

    def test_all_scores_tied_with_unequal_class_counts(self):
        result = metrics([0.0] * 4, [0, 1, 1, 1])
        self.assertEqual(result["roc_auc"], 0.5)
        self.assertEqual(result["accuracy"], 0.25)
        self.assertAlmostEqual(result["nll"], math.log(2))

    def test_nll_stays_finite_for_wrong_and_right_extreme_logits(self):
        result = metrics([-1000, 1000, -1000, 1000, 0, 0], [0, 1, 1, 0, 1, 0])
        self.assertAlmostEqual(result["nll"], (2000 + 2 * math.log(2)) / 6)
        self.assertEqual(metrics([-1000, 1000], [0, 1])["nll"], 0.0)

    def test_nll_mean_avoids_sum_overflow(self):
        largest = np.finfo(np.float64).max
        with np.errstate(over="raise"):
            result = metrics([largest, -largest], [0, 1])
        self.assertEqual(result["nll"], largest)

    def test_rejects_unaligned_nonbinary_nonfinite_and_one_class_inputs(self):
        cases = (
            ([1.0], [0, 1], "aligned"),
            ([[1.0], [0.0]], [[0], [1]], "one-dimensional"),
            ([1.0, 0.0], [0, 0.1], "binary"),
            ([1.0, 0.0], [0, np.nan], "binary"),
            ([np.nan, 1.0], [0, 1], "finite"),
            ([np.inf, 1.0], [0, 1], "finite"),
            ([1j, 0.0], [0, 1], "real"),
            ([1.0, 0.0], [0, 0], "both label classes"),
            ([], [], "both label classes"),
        )
        for margins, labels, message in cases:
            with self.subTest(margins=margins, labels=labels):
                with self.assertRaisesRegex(ValueError, message):
                    metrics(margins, labels)


class PairedContrastTests(unittest.TestCase):
    def test_scaled_summary_preserves_seed_order_and_uses_fixed_student_t(self):
        order = np.array([9, 1, 2, 0, 8, 4, 6, 7, 3, 5])
        result = paired_contrast(order / 100, scale=100)
        expected_sd = math.sqrt(82.5 / 9)
        half_width = 2.262 * expected_sd / math.sqrt(10)

        self.assertEqual(result["mean"], 4.5)
        self.assertEqual(result["range"], [0.0, 9.0])
        np.testing.assert_allclose(result["by_seed"], order)
        self.assertAlmostEqual(result["sd"], expected_sd)
        np.testing.assert_allclose(result["ci95"], [4.5 - half_width, 4.5 + half_width])
        json.dumps(result, allow_nan=False)

    def test_default_scale_preserves_signed_nll_difference_and_zero_sd(self):
        result = paired_contrast([-0.125] * 10)
        self.assertEqual(result, {
            "mean": -0.125,
            "range": [-0.125, -0.125],
            "by_seed": [-0.125] * 10,
            "sd": 0.0,
            "ci95": [-0.125, -0.125],
        })

    def test_rejects_bad_count_shape_nonfinite_difference_or_scale(self):
        for values in ([0.0] * 9, [0.0] * 11, [[0.0]] * 10, [0.0] * 9 + [np.nan]):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "ten finite"):
                paired_contrast(values)
        with self.assertRaisesRegex(ValueError, "scale must be finite"):
            paired_contrast([0.0] * 10, scale=np.inf)


if __name__ == "__main__":
    unittest.main()
