import unittest

from polarattn.analysis import count_predictions, primary_summary


S = "signed-pow2_l1"
M = "magnitude-pow2_l1"
X = "signed-max_gap2"


def cells(signed, magnitude, max_gap, n):
    return {
        S: {"correct": signed, "n": n},
        M: {"correct": magnitude, "n": n},
        X: {"correct": max_gap, "n": n},
    }


class TestPrimarySummary(unittest.TestCase):
    def test_ten_seed_hand_written_counts_and_paired_intervals(self):
        counts = {
            "0": cells(744, 726, 740, 872),
            "1": cells(739, 725, 739, 872),
            "2": cells(752, 732, 761, 872),
            "3": cells(748, 736, 740, 872),
            "4": cells(750, 734, 755, 872),
            "5": cells(742, 722, 735, 872),
            "6": cells(761, 739, 764, 872),
            "7": cells(735, 720, 745, 872),
            "8": cells(747, 724, 741, 872),
            "9": cells(758, 741, 756, 872),
        }
        counts["0"]["binary-pow2_l1"] = None  # Unrelated cells are not analyzed.
        summary = primary_summary(dict(reversed(list(counts.items()))))
        self.assertEqual(summary["n_seeds"], 10)
        self.assertEqual(summary["confidence"], 0.975)
        self.assertEqual(summary["delta_pp"], 0.5)
        self.assertEqual(set(summary["comparisons"]), {"qk_sign", "signed_mapping"})

        cases = (
            (
                "qk_sign", S, M, [18, 14, 20, 12, 16, 20, 22, 15, 23, 17],
                2.029816513761468, 0.4083241649304765, (1.6831186808465606, 2.3765143466763754),
                "practical_advantage",
            ),
            (
                "signed_mapping", X, S, [-4, 0, 9, -8, 5, -7, 3, 10, -6, -2],
                0.0, 0.7490794320437854, (-0.6360246051441226, 0.6360246051441226),
                "undetermined",
            ),
        )
        # Hand-derived (sum, sum of squares) = (177, 3247) and (0, 384).
        # Interval references use the independently integrated df=9 t CDF.
        for name, left, right, differences, mean, sd, interval, verdict in cases:
            with self.subTest(comparison=name):
                result = summary["comparisons"][name]
                self.assertEqual((result["left_cell"], result["right_cell"]), (left, right))
                self.assertEqual(list(result["per_seed"]), list(counts))
                for seed, difference in zip(counts, differences):
                    record = result["per_seed"][seed]
                    self.assertEqual(record["left"], counts[seed][left])
                    self.assertEqual(record["right"], counts[seed][right])
                    self.assertAlmostEqual(record["difference_pp"], 100 * difference / 872, places=12)
                self.assertAlmostEqual(result["mean_pp"], mean, places=12)
                self.assertAlmostEqual(result["sample_sd_pp"], sd, places=12)
                lower, upper = result["ci_pp"]
                self.assertAlmostEqual(lower, interval[0], places=12)
                self.assertAlmostEqual(upper, interval[1], places=12)
                self.assertEqual(result["verdict"], verdict)

    def test_smoke_uses_df_one(self):
        counts = {"first": cells(700, 700, 700, 1000), "second": cells(702, 700, 702, 1000)}
        summary = primary_summary(counts)
        self.assertEqual(summary["n_seeds"], 2)
        result = summary["comparisons"]["qk_sign"]
        self.assertAlmostEqual(result["mean_pp"], 0.1, places=12)
        self.assertAlmostEqual(result["sample_sd_pp"], 0.1414213562373095, places=12)
        # SE = 0.1 pp; inverse Cauchy CDF at 0.9875 is tan(39*pi/80).
        lower, upper = result["ci_pp"]
        self.assertAlmostEqual(lower, -2.445169957935708, places=12)
        self.assertAlmostEqual(upper, 2.645169957935708, places=12)
        self.assertEqual(result["verdict"], "undetermined")

    def test_strict_decision_bounds(self):
        for difference, forward, reverse in (
            (4, "approximately_equivalent", "approximately_equivalent"),
            (5, "undetermined", "undetermined"),
            (6, "practical_advantage", "reverse_advantage"),
        ):
            with self.subTest(difference=difference):
                counts = {str(i): cells(500, 500 - difference, 500 - difference, 1000) for i in range(10)}
                results = primary_summary(counts)["comparisons"]
                for name, pp, verdict in (
                    ("qk_sign", difference / 10, forward),
                    ("signed_mapping", -difference / 10, reverse),
                ):
                    self.assertEqual(results[name]["sample_sd_pp"], 0.0)
                    self.assertEqual(results[name]["ci_pp"], [pp, pp])
                    self.assertEqual(results[name]["verdict"], verdict)

    def test_invalid_seed_counts_keys_and_cells(self):
        good = cells(1, 0, 2, 2)
        for counts in (
            [], {}, {"only": good}, {str(i): good for i in range(9)},
            {str(i): good for i in range(11)}, {1: good, "2": good},
            {"1": [], "2": good}, {"1": {S: good[S], X: good[X]}, "2": good},
        ):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                primary_summary(counts)

    def test_invalid_count_fields_and_mismatched_panel_sizes(self):
        good = cells(1, 0, 2, 2)
        for record in (
            [1, 2], {"n": 2}, {"correct": 1}, {"correct": 1, "n": 2, "extra": 0},
            {"correct": True, "n": 2}, {"correct": 1, "n": True},
            {"correct": "1", "n": 2}, {"correct": 1, "n": 2.0},
            {"correct": 0, "n": 0}, {"correct": 0, "n": -2},
            {"correct": -1, "n": 2}, {"correct": 3, "n": 2}, {"correct": 1, "n": 3},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                primary_summary({"1": good, "2": {**good, M: record}})
        with self.assertRaises(ValueError):
            primary_summary({"1": good, "2": cells(1, 0, 2, 3)})


class TestCountPredictions(unittest.TestCase):
    def test_counts_generator_and_id_gaps(self):
        rows = [
            {"id": 0, "label": 1, "pred": 1},
            {"id": 4, "label": 1, "pred": 0},
            {"id": 8, "label": 0, "pred": 0},
        ]
        self.assertEqual(count_predictions(iter(rows)), {"correct": 2, "n": 3})
        self.assertEqual(count_predictions([]), {"correct": 0, "n": 0})

    def test_rejects_duplicate_or_reordered_ids(self):
        for ids in ((7, 7), (7, 3)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                count_predictions([{"id": i, "label": 0, "pred": 0} for i in ids])

    def test_rejects_malformed_rows(self):
        valid = {"id": 1, "label": 0, "pred": 1}
        for row in (
            (1, 0, 1), None, {"id": 1, "label": 0}, {**valid, "logits": 0},
            {**valid, "id": True}, {**valid, "label": False}, {**valid, "pred": True},
            {**valid, "id": 1.0}, {**valid, "label": "0"}, {**valid, "pred": None},
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                count_predictions([row])
        for rows in (None, {}, ""):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                count_predictions(rows)


if __name__ == "__main__":
    unittest.main()
