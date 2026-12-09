"""Hand-calculated mechanism fixtures and independent A2 audit regressions."""

import json
import unittest

import numpy as np

from ptc_lif.fast_weights_a2_audit import audit, gram_units
from ptc_lif.fast_weights_a2_core import group_metrics, probe, replay


ONE_HOT = np.eye(16)
ENCODINGS = ("binary", "ternary", "unsigned")
ATOL = 1e-10


def key(positive=(), negative=()):
    raw = np.zeros(64, dtype=np.int8)
    raw[list(positive)], raw[list(negative)] = 1, -1
    return raw


def disjoint(start):
    return key(range(start, start + 4), range(start + 4, start + 8))


def episode(keys, initial, targets, *, early=False, permutation=None):
    """Construct tiny A2-ordered fixture arrays without using the generator."""
    n = len(keys)
    initial, targets = np.array([initial]), np.array([targets])
    old = np.arange(n // 2) if permutation is None else np.array(permutation)
    rewrite = old + n // 2
    blocks = [(rewrite, initial[:, rewrite]), (old, initial[:, old]), (rewrite, targets[:, rewrite])]
    if early:
        blocks[1], blocks[2] = blocks[2], blocks[1]
    ids, labels = zip(*blocks, strict=True)
    return np.array([keys]), np.concatenate(ids)[None, :], np.concatenate(labels, axis=1), targets, initial, (
        None if early else n)


class FastWeightsA2CoreTests(unittest.TestCase):
    def replay(self, fixture, encoding, rule, eta):
        keys, ids, labels, targets, initial, r1 = fixture
        actual = replay(keys, ids, labels, targets, r1, encoding, rule, eta)
        metrics = group_metrics(actual[0], targets, initial, actual[1])
        return actual, metrics

    def audit(self, fixture, encoding, rule, eta, actual, metrics, **kwargs):
        return audit(*fixture, encoding, rule, eta, actual, metrics, **kwargs)

    def assertClose(self, actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL)

    def test_zero_keys_are_skipped_and_zero_queries_read_exact_zero(self):
        fixture = episode([disjoint(0), key(), key(), disjoint(8)], [1, 7, 8, 3], [1, 7, 5, 2])
        for encoding in ENCODINGS:
            for rule in ("add", "delta"):
                with self.subTest(encoding=encoding, rule=rule):
                    actual, metrics = self.replay(fixture, encoding, rule, 1)
                    final, before, after = actual
                    for snapshot in actual:
                        np.testing.assert_array_equal(snapshot[0, [1, 2]], np.zeros((2, 16)))
                    np.testing.assert_array_equal(before, after)  # First R1 event has a zero key.
                    self.assertClose(final[0, 0], ONE_HOT[1])
                    self.assertClose(final[0, 3], ONE_HOT[2] + (ONE_HOT[3] if rule == "add" else 0))
                    self.assertEqual((metrics["o_n"][0], metrics["r_n"][0]), (2, 2))
                    self.audit(fixture, encoding, rule, 1, actual, metrics)
        # A nonzero raw key can also become zero after binary encoding.
        negative_only = key(negative=[16, 17, 18, 19])
        fixture = episode([disjoint(0), negative_only], [1, 4], [1, 2])
        for rule in ("add", "delta"):
            actual, _ = self.replay(fixture, "binary", rule, 1)
            np.testing.assert_array_equal(actual[0][0, 1], np.zeros(16))
            np.testing.assert_array_equal(actual[1], actual[2])

    def test_distinct_logical_ids_survive_collisions(self):
        raw = [disjoint(0), key(range(4), range(8, 12))]
        self.assertFalse(np.array_equal(*raw))
        fixture = episode(raw, [1, 3], [1, 2])
        for rule in ("add", "delta"):
            with self.subTest(rule=rule):
                actual, metrics = self.replay(fixture, "binary", rule, 1)
                final, before, _ = actual
                self.assertClose(final[0, 0], final[0, 1])
                if rule == "add":
                    self.assertClose(final[0, 0], ONE_HOT[1] + ONE_HOT[2] + ONE_HOT[3])
                    self.assertEqual((metrics["o_top1_count"][0], metrics["r_success_count"][0]), (1, 0))
                else:
                    self.assertClose(final[0, 0], ONE_HOT[2])
                    self.assertClose(before[0, 1], ONE_HOT[1])
                    self.assertEqual((metrics["o_top1_count"][0], metrics["r_success_count"][0]), (0, 1))
                diagnosis = self.audit(fixture, "binary", rule, 1, actual, metrics, episode_ids=[17])
                self.assertEqual(diagnosis["episodes"], [17])
                self.assertEqual(diagnosis["collision_pairs"], [1])
                self.assertEqual((metrics["o_n"][0], metrics["r_n"][0]), (1, 1))
        # Opposite raw signs collide under unsigned encoding, but are antipodal in ternary.
        fixture = episode([raw[0], -raw[0]], [1, 3], [1, 2])
        for encoding, collision, antipodal in (("binary", 0, 0), ("ternary", 0, 1), ("unsigned", 1, 0)):
            actual, metrics = self.replay(fixture, encoding, "add", 1)
            diagnosis = self.audit(fixture, encoding, "add", 1, actual, metrics)
            self.assertEqual(diagnosis["collision_pairs"], [collision])
            self.assertEqual(diagnosis["antipodal_pairs"], [antipodal])

    def test_add_is_invariant_to_block_exchange_but_delta_need_not_be(self):
        raw = [disjoint(0), disjoint(16), key([0, 1, 10, 11], [4, 5, 12, 13]), disjoint(24)]
        late, early = (
            episode(raw, [0, 1, 2, 3], [0, 1, 4, 5], early=order, permutation=[1, 0])
            for order in (False, True)
        )
        np.testing.assert_array_equal(late[1], [[3, 2, 1, 0, 3, 2]])
        np.testing.assert_array_equal(early[1], [[3, 2, 3, 2, 1, 0]])
        for encoding in ENCODINGS:
            for rule in ("add", "delta"):
                with self.subTest(encoding=encoding, rule=rule):
                    late_actual, late_metrics = self.replay(late, encoding, rule, 1)
                    early_actual, early_metrics = self.replay(early, encoding, rule, 1)
                    self.assertIsNone(early_actual[1])
                    self.assertIsNone(early_actual[2])
                    self.assertNotIn("o_pre_top1_count", early_metrics)
                    self.assertNotIn("o_delta_margin", early_metrics)
                    if rule == "add":
                        self.assertClose(late_actual[0], early_actual[0])
                    else:
                        self.assertGreater(np.max(np.abs(late_actual[0] - early_actual[0])), 0.1)
                    for fixture, actual, metrics in ((late, late_actual, late_metrics),
                                                     (early, early_actual, early_metrics)):
                        diagnosis = self.audit(fixture, encoding, rule, 1, actual, metrics)
                        self.assertLessEqual(diagnosis["legacy_unit_step"]["a0_recall"]["final"], ATOL)
                        self.assertLessEqual(diagnosis["legacy_unit_step"]["a1_recall"]["final"], ATOL)
                        if fixture is late:
                            self.assertLessEqual(diagnosis["legacy_unit_step"]["a1_append"], ATOL)

    def test_isolated_rewrite_shrinks_residual_for_every_registered_step(self):
        fixture = episode([disjoint(0), disjoint(8)], [0, 1], [0, 2])
        for encoding in ENCODINGS:
            for eta in (0.25, 0.5, 1.0):
                with self.subTest(encoding=encoding, eta=eta):
                    actual, metrics = self.replay(fixture, encoding, "delta", eta)
                    final, before, after = actual
                    self.assertClose(before[0, 0], eta * ONE_HOT[0])  # O0 also uses eta.
                    self.assertClose(before[0, 1], eta * ONE_HOT[1])  # R0 also uses eta.
                    self.assertClose(after[0, 0], before[0, 0])
                    self.assertClose(after[0, 1] - ONE_HOT[2], (1 - eta) * (before[0, 1] - ONE_HOT[2]))
                    self.assertClose(final[0, 1], eta * ONE_HOT[2] + eta * (1 - eta) * ONE_HOT[1])
                    self.assertEqual(metrics["r_success_count"][0], 1)
                    diagnosis = self.audit(fixture, encoding, "delta", eta, actual, metrics)
                    if eta != 1:
                        self.assertIsNone(diagnosis["legacy_unit_step"])
                    add, _ = self.replay(fixture, encoding, "add", eta)
                    self.assertClose(add[0][0], np.stack((ONE_HOT[0], ONE_HOT[1] + ONE_HOT[2])))

    def test_signed_rho_probe_has_expected_readout_and_bucket_effects(self):
        raw = [key([4, 5, 8, 9], [0, 1, 10, 11]), key([2, 3, 12, 13], [6, 7, 14, 15]),
               disjoint(16), disjoint(0), disjoint(24), disjoint(32)]
        fixture = episode(raw, [0, 1, 2, 3, 4, 5], [0, 1, 2, 6, 7, 8])
        keys, ids, labels, targets, _, r1 = fixture
        units = gram_units(keys, "ternary")
        np.testing.assert_array_equal(units[0, :3, 3], [-4, 4, 0])
        for rule, eta in (("add", 1), ("delta", 1), ("delta", 0.25)):
            with self.subTest(rule=rule, eta=eta):
                actual, metrics = self.replay(fixture, "ternary", rule, eta)
                _, before, after = actual
                step = ONE_HOT[6] - before[0, 3] if rule == "delta" else ONE_HOT[6]
                expected = eta * np.array([-0.5, 0.5, 0.0])[:, None] * step
                self.assertClose(after[0, :3] - before[0, :3], expected)
                counts, sums, deviations = probe(keys, ids, labels, targets, r1, "ternary", rule, eta,
                                                  units, [[False, True, False]], before, after)
                np.testing.assert_array_equal(counts, [[1, 0, 0, 0, 1, 1, 0, 1]])
                effects = np.zeros((3, 3))
                for i, increment in enumerate(expected):
                    residual = before[0, i] - ONE_HOT[i]
                    next_score = before[0, i] + increment
                    others = np.arange(16) != i
                    effects[i] = (np.linalg.norm(increment), 2 * residual @ increment + increment @ increment,
                                  increment[i] - (next_score[others].max() - before[0, i, others].max()))
                self.assertClose(sums[0, [0, 5, 4]], effects)
                self.assertClose(sums[0, 7], effects[0])
                self.assertClose(sums[0, [1, 2, 3, 6]], 0)
                self.assertTrue(all(error <= ATOL for error in deviations.values()))
                self.audit(fixture, "ternary", rule, eta, actual, metrics, expected_gram=units)

    def test_top1_uses_epsilon_but_rewrite_checks_all_competitors(self):
        eps = 1e-12
        just_over = np.nextafter(eps, np.inf)
        scores = np.full((1, 8, 16), -1.0)
        targets = np.array([[2, 1, 2, 2, 1, 1, 1, 1]])
        initial = np.array([[2, 1, 2, 2, 2, 2, 2, 2]])
        scores[0, :4, 1:3] = [[0, eps], [0, eps * 0.75], [0, just_over], [2 * eps, 0]]
        scores[0, 4:, 1:4] = [[1, 1, -1], [1, 0, 1 + 2 * eps], [1, 0, 1], [just_over, 0, -1]]
        metrics = group_metrics(scores, targets, initial, ONE_HOT[targets])
        self.assertEqual(metrics["o_top1_count"][0], 2)
        self.assertEqual(metrics["o_margin_le_eps_count"][0], 3)
        self.assertLess(abs(metrics["o_margin_p10"][0] - (-2 + 0.3 * 1.25) * eps), 1e-27)
        self.assertEqual(metrics["r_success_count"][0], 1)
        self.assertEqual(metrics["r_top1_count"][0], 3)
        self.assertEqual(metrics["r_new_old_tie_count"][0], 1)
        self.assertEqual(metrics["o_pre_top1_count"][0], 4)
        self.assertEqual(metrics["o_delta_top1"][0], -0.5)
        for group in ("o", "r"):
            self.assertClose(metrics[f"{group}_se"], metrics[f"{group}_bias"] + metrics[f"{group}_centered"])

    def test_gram_spectrum_does_not_predict_sequential_delta_instability(self):
        raw = [disjoint(start) for start in (16, 24, 32)] + [key([0, 1, 2, extra], range(8, 12))
                                                               for extra in (3, 4, 5)]
        keys = np.array([raw])
        gram = gram_units(keys, "binary")[0, 3:, 3:] / 8
        self.assertClose(gram, 0.75 + 0.25 * np.eye(3))
        largest = np.linalg.eigvalsh(gram)[-1]
        self.assertAlmostEqual(largest, 2.5)
        self.assertGreater(abs(1 - largest), 1)  # Synchronous gradient step in that eigendirection.

        ids = np.array([[3, 4, 5, 3, 0, 1, 2, 5, 4]])
        labels_a = np.array([[0, 4, 5, 6, 7, 8, 9, 10, 11]])
        labels_b = labels_a.copy()
        labels_b[0, 0] = 1  # Distinct starting weights; all subsequent writes identical.
        normalized = (keys[0] > 0) * 0.5
        difference = np.outer(ONE_HOT[0] - ONE_HOT[1], normalized[3])
        for t in (1, 2, 3):
            with self.subTest(write=t):
                write_key = normalized[ids[0, t]]
                _, pre_a, post_a = replay(keys, ids, labels_a, labels_a[:, :6], t, "binary", "delta", 1)
                _, pre_b, post_b = replay(keys, ids, labels_b, labels_a[:, :6], t, "binary", "delta", 1)
                self.assertClose(pre_a[0] - pre_b[0], normalized @ difference.T)
                before_norm = np.square(difference).sum()
                component = difference @ write_key
                difference = difference - np.outer(component, write_key)
                self.assertClose(post_a[0] - post_b[0], normalized @ difference.T)
                self.assertClose(difference @ write_key, 0)
                self.assertClose(np.square(difference).sum(), before_norm - np.square(component).sum())

    def test_audit_arbitrates_exact_boundary_and_refuses_corrupt_artifacts(self):
        # Deliberately put an isolated O margin exactly on the independent
        # rational epsilon. This step is for this fixture, not a registered cell.
        eps = 1e-12
        fixture = episode([disjoint(0), disjoint(8)], [1, 3], [1, 2], early=True)
        actual, metrics = self.replay(fixture, "binary", "delta", eps)
        perturbed = actual[0].copy()
        perturbed[0, 0, 1] = np.nextafter(eps, np.inf)
        supplied = (perturbed, None, None)
        targets, initial = fixture[3:5]
        diagnosed = self.audit(fixture, "binary", "delta", eps, supplied,
                               group_metrics(perturbed, targets, initial), episode_ids=[1023])
        self.assertEqual({d["comparison"] for d in diagnosed["boundary_differences"]}, {"top1", "margin_gt_eps"})
        for boundary in diagnosed["boundary_differences"]:
            self.assertEqual((boundary["episode_id"], boundary["query_id"]), (1023, 0))
            self.assertEqual(boundary["exact_value"], "1/1000000000000")
            self.assertNotEqual(boundary["official"], boundary["exact"])
        json.dumps(diagnosed, allow_nan=False)
        for corruption in (1e-11, 1e-4):
            bad = perturbed.copy()
            bad[0, 0, 1] += corruption
            with self.assertRaisesRegex(ValueError, "classification difference|absolute deviation"):
                self.audit(fixture, "binary", "delta", eps, (bad, None, None), group_metrics(bad, targets, initial))
        bad_metrics = dict(metrics, o_top1_count=metrics["o_top1_count"] + 1)
        with self.assertRaisesRegex(ValueError, "o_top1_count"):
            self.audit(fixture, "binary", "delta", eps, actual, bad_metrics)
        with self.assertRaisesRegex(ValueError, "integer Gram"):
            self.audit(fixture, "binary", "delta", eps, actual, metrics, expected_gram=np.zeros((1, 2, 2)))


if __name__ == "__main__":
    unittest.main()
