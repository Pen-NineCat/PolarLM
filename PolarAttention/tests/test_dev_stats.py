import json
from fractions import Fraction
from math import sqrt
import unittest

from polarattn.dev_stats import summarize


SP, SX, SS = "signed-pow2_l1", "signed-max_gap2", "signed-softmax"
MP, MX, MS = "magnitude-pow2_l1", "magnitude-max_gap2", "magnitude-softmax"
BP, BX, CS = "binary-pow2_l1", "binary-max_gap2", "continuous-softmax"
ARMS = (SP, SX, SS, MP, MX, MS, BP, BX, CS)


def _fixture():
    result = {}
    for seed in reversed(range(10)):
        base = 200 + 3 * seed
        result[seed] = dict(zip(reversed(ARMS), reversed((
            base + 4, base + seed, base + 12,
            base + 1, base + 2 * seed - 2, base + 8,
            base - 1, base + 2, base + 20,
        )), strict=True))
    return result


def _paired(values, n_rows):
    base = n_rows // 2
    return {
        seed: {**dict.fromkeys(ARMS, base), MP: base - value, SX: base - value}
        for seed, value in enumerate(values)
    }


class TestDevStats(unittest.TestCase):
    def test_complete_matrix_primary_accuracy_and_json(self):
        counts = _fixture()
        result = summarize(counts, n_rows=400)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result["seeds"], list(range(10)))
        self.assertEqual(result["n_seeds"], 10)
        self.assertEqual(result["n_rows"], 400)
        self.assertEqual(list(result["per_arm"]), list(ARMS))
        self.assertEqual(list(result["per_arm"][SP]["per_seed"]), list(map(str, range(10))))
        self.assertEqual(result["per_arm"][SP]["per_seed"]["2"], {"correct": 210, "accuracy_pp": 52.5})

        primary = result["primary"]
        self.assertEqual({k: primary[k] for k in primary if k != "comparisons"}, {
            "confidence": 0.975, "family_confidence": 0.95, "df": 9,
            "t_critical": 2.6850108468164553, "delta_pp": 0.5,
        })
        comparisons = primary["comparisons"]
        self.assertEqual(set(comparisons), {"qk_sign", "signed_mapping"})
        qk = comparisons["qk_sign"]
        self.assertEqual((qk["left_cell"], qk["right_cell"]), (SP, MP))
        self.assertEqual(qk["per_seed"]["2"], {
            "left": {"correct": 210, "n": 400}, "right": {"correct": 207, "n": 400}, "difference_pp": 0.75,
        })
        self.assertEqual(qk["mean_pp"], 0.75)
        self.assertEqual(qk["sample_sd_pp"], 0)
        self.assertEqual(qk["ci_pp"], [0.75, 0.75])
        self.assertEqual(qk["verdict"], "practical_advantage")

        mapping = comparisons["signed_mapping"]
        self.assertEqual((mapping["left_cell"], mapping["right_cell"]), (SX, SP))
        self.assertEqual(mapping["per_seed"]["2"]["difference_pp"], -0.5)
        self.assertEqual(mapping["mean_pp"], 0.125)
        sd_pp = sqrt(55 / 6) / 4  # Sample SD of consecutive integer counts, scaled to pp.
        self.assertAlmostEqual(mapping["sample_sd_pp"], sd_pp)
        self.assertAlmostEqual(mapping["ci_pp"][0], 0.125 - primary["t_critical"] * sd_pp / sqrt(10))
        self.assertAlmostEqual(mapping["ci_pp"][1], 0.125 + primary["t_critical"] * sd_pp / sqrt(10))
        self.assertEqual(mapping["verdict"], "undetermined")
        self.assertEqual(counts, _fixture())

    def test_auxiliary_directions_interaction_and_anchor(self):
        aux = summarize(_fixture(), n_rows=400)["auxiliary"]
        self.assertEqual((aux["confidence"], aux["df"], aux["t_critical"]), (0.95, 9, 2.2621571628540993))
        expected = {
            "signed_minus_binary_pow2_l1": (SP, BP),
            "magnitude_minus_binary_pow2_l1": (MP, BP),
            "signed_minus_binary_max_gap2": (SX, BX),
            "magnitude_minus_binary_max_gap2": (MX, BX),
            "signed_max_gap2_minus_pow2_l1": (SX, SP),
            "signed_softmax_minus_pow2_l1": (SS, SP),
            "signed_softmax_minus_max_gap2": (SS, SX),
            "magnitude_max_gap2_minus_pow2_l1": (MX, MP),
            "magnitude_softmax_minus_pow2_l1": (MS, MP),
            "magnitude_softmax_minus_max_gap2": (MS, MX),
            "binary_max_gap2_minus_pow2_l1": (BX, BP),
            "signed_minus_magnitude_softmax": (SS, MS),
        }
        comparisons = aux["comparisons"]
        self.assertEqual(set(comparisons), {*expected, "mapping_by_polarity"})
        for name, (left, right) in expected.items():
            with self.subTest(name=name):
                self.assertEqual(comparisons[name]["terms"], {left: 1, right: -1})
                self.assertNotIn("verdict", comparisons[name])

        interaction = comparisons["mapping_by_polarity"]
        self.assertEqual(interaction["terms"], {SX: 1, MX: -1, SP: -1, MP: 1})
        self.assertEqual(interaction["per_seed"]["2"], {
            "correct_by_arm": {SX: 208, MX: 208, SP: 210, MP: 207}, "difference_pp": -0.75,
        })
        self.assertEqual(interaction["mean_pp"], -1.375)
        width = aux["t_critical"] * (sqrt(55 / 6) / 4) / sqrt(10)
        self.assertAlmostEqual(interaction["ci_pp"][0], -1.375 - width)
        self.assertAlmostEqual(interaction["ci_pp"][1], -1.375 + width)
        self.assertNotIn("verdict", interaction)

        anchor = aux["continuous_anchor"]
        self.assertEqual(anchor["arm"], CS)
        self.assertEqual(anchor["mean_pp"], 58.375)
        self.assertAlmostEqual(anchor["sample_sd_pp"], 3 * sqrt(55 / 6) / 4)
        self.assertAlmostEqual(anchor["ci_pp"][0], 58.375 - 3 * width)
        self.assertAlmostEqual(anchor["ci_pp"][1], 58.375 + 3 * width)
        self.assertNotIn("verdict", anchor)

    def test_strict_zero_sd_uses_counts_not_floats(self):
        # Adjacent count differences straddle +/-0.5 pp but display identically.
        at_margin = 2**54
        for offset, positive, negative in (
            (-1, "approximately_equivalent", "approximately_equivalent"),
            (0, "undetermined", "undetermined"),
            (1, "practical_advantage", "reverse_advantage"),
        ):
            with self.subTest(offset=offset):
                n_rows = 200 * at_margin
                result = summarize(_paired([at_margin + offset] * 10, n_rows), n_rows=n_rows)
                for name, endpoint, verdict in (("qk_sign", 0.5, positive), ("signed_mapping", -0.5, negative)):
                    contrast = result["primary"]["comparisons"][name]
                    self.assertEqual(contrast["sample_sd_pp"], 0.0)
                    self.assertEqual(contrast["ci_pp"], [endpoint, endpoint])
                    self.assertEqual(contrast["verdict"], verdict)

    def test_strict_bounds_with_nonzero_sd(self):
        p, q = Fraction("2.6850108468164553").as_integer_ratio()
        base = 2 * p
        # Nine identical differences and one 10q counts larger give a
        # count-space mean of base+q and SE of q; the t half-width is p.
        # At offset zero the interval touches +0.5 pp (or -0.5 in reverse).
        n_rows = 200 * (base + q - p)
        for offset, positive, negative in (
            (-1, "undetermined", "undetermined"),
            (0, "undetermined", "undetermined"),
            (1, "practical_advantage", "reverse_advantage"),
        ):
            with self.subTest(offset=offset):
                diffs = [base + offset] * 9 + [base + offset + 10 * q]
                contrasts = summarize(_paired(diffs, n_rows), n_rows=n_rows)["primary"]["comparisons"]
                self.assertGreater(contrasts["qk_sign"]["sample_sd_pp"], 0)
                self.assertEqual(contrasts["qk_sign"]["verdict"], positive)
                self.assertEqual(contrasts["signed_mapping"]["verdict"], negative)

        # The same construction tests touching the upper equivalence bound.
        n_rows = 200 * (base + q + p)
        for offset, verdict in ((-1, "approximately_equivalent"), (0, "undetermined"), (1, "undetermined")):
            with self.subTest(offset=offset):
                diffs = [base + offset] * 9 + [base + offset + 10 * q]
                contrasts = summarize(_paired(diffs, n_rows), n_rows=n_rows)["primary"]["comparisons"]
                self.assertEqual(contrasts["qk_sign"]["verdict"], verdict)
                self.assertEqual(contrasts["signed_mapping"]["verdict"], verdict)

    def test_zero_crossing_is_not_necessarily_equivalence(self):
        for n_rows, verdict in ((100, "undetermined"), (1000, "approximately_equivalent")):
            with self.subTest(n_rows=n_rows):
                result = summarize(_paired([-1, 1] * 5, n_rows), n_rows=n_rows)
                qk = result["primary"]["comparisons"]["qk_sign"]
                self.assertLess(qk["ci_pp"][0], 0)
                self.assertGreater(qk["ci_pp"][1], 0)
                self.assertEqual(qk["verdict"], verdict)

    def test_rejects_invalid_row_seed_arm_and_count_inputs(self):
        valid = _fixture()
        for n_rows in (0, -1, True, 400.0, "400", None):
            with self.subTest(n_rows=n_rows), self.assertRaises(ValueError):
                summarize(valid, n_rows=n_rows)
        missing_zero = {s: cells for s, cells in valid.items() if s != 0}
        for counts in (
            None, [], {}, missing_zero, {**valid, 10: valid[0]},
            {**missing_zero, 10: valid[0]}, {**missing_zero, "0": valid[0]},
            {**missing_zero, 0.0: valid[0]},
            {**{s: cells for s, cells in valid.items() if s != 1}, True: valid[1]},
            {**valid, 0: []}, {**valid, 0: {a: c for a, c in valid[0].items() if a != CS}},
            {**valid, 0: {**valid[0], "binary-softmax": 100}},
        ):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                summarize(counts, n_rows=400)
        for bad in (True, -1, 401, 1.0, "1", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize({**valid, 0: {**valid[0], CS: bad}}, n_rows=400)


if __name__ == "__main__":
    unittest.main()
