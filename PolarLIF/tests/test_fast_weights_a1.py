import unittest
from dataclasses import fields

import numpy as np
import torch

from ptc_lif.fast_weights_a1 import (
    Episodes, _top1, bootstrap, generate_episodes, measure, paired_effects, summarize,
)


class A1ProtocolTests(unittest.TestCase):
    def test_generator_balanced_distinct_keys_and_last_write_targets(self):
        for overwrite in (False, True):
            batch = generate_episodes(32, overwrite, 5)
            repeat = generate_episodes(32, overwrite, 5)
            prefix = generate_episodes(32, overwrite, 2)
            for f in fields(Episodes):
                np.testing.assert_array_equal(getattr(batch, f.name), getattr(repeat, f.name))
                np.testing.assert_array_equal(getattr(batch, f.name)[:2], getattr(prefix, f.name))
            np.testing.assert_array_equal((batch.keys == 1).sum(-1), 4)
            np.testing.assert_array_equal((batch.keys == -1).sum(-1), 4)
            for i in range(5):
                self.assertEqual(len(np.unique(batch.keys[i], axis=0)), 32)
                np.testing.assert_array_equal(batch.write_ids[i, :32], np.arange(32))
                updates = batch.write_ids[i, 32:]
                self.assertEqual(len(set(updates)), 16 if overwrite else 0)
                original = batch.write_labels[i, :32]
                self.assertTrue(np.all(original[updates] != batch.write_labels[i, 32:]))
                expected = original.copy()
                expected[updates] = batch.write_labels[i, 32:]
                np.testing.assert_array_equal(batch.targets[i], expected)
                np.testing.assert_array_equal(np.flatnonzero(batch.rewritten[i]), sorted(updates))
                self.assertNotEqual(expected[batch.probe_ids[i]], batch.probe_labels[i])

    def test_geometry_collision_and_probe_buckets_exclude_only_own_key(self):
        keys = np.zeros((1, 4, 64), dtype=np.int8)
        keys[0, 0, :4], keys[0, 0, 4:8] = 1, -1
        keys[0, 1, :4], keys[0, 1, 8:12] = 1, -1
        keys[0, 2] = -keys[0, 0]
        keys[0, 3, 12:16], keys[0, 3, 16:20] = 1, -1
        ids = np.arange(4)[None, :]
        episodes = Episodes(keys, ids, ids, ids, np.zeros_like(ids, dtype=bool),
                            np.array([0]), np.array([5]))
        stats = measure(episodes)
        np.testing.assert_array_equal(stats['collision_keys'], [[2, 0, 2]])
        np.testing.assert_array_equal(stats['similarity_hist'].sum(axis=-1), 6)
        self.assertEqual(stats['similarity_hist'][1, 0], 1)  # antipodal ternary pair
        np.testing.assert_array_equal(stats['probe_counts'][0], [[3, 0, 2, 1], [3, 1, 1, 1], [3, 0, 1, 2]])
        np.testing.assert_array_equal(stats['probe_sums'][..., 2], 0)  # orthogonal reads
        np.testing.assert_allclose(stats['probe_sums'][..., 0], stats['probe_sums'][..., 1:].sum(-1))
        self.assertTrue(np.isnan(stats['metrics'][..., 1, :]).all())
        summary = summarize(stats, 4, False)
        self.assertNotIn('rewritten', summary['cells']['binary/add']['recall'])
        self.assertIsNone(summary['cells']['binary/delta']['append_probe']['negative']['mean_squared_l2_change'])

    def test_top1_uses_first_numerically_tied_class(self):
        logits = torch.tensor([[[1.0, 1.0 + 1e-14], [0.99, 1.0], [-2.0, -2.0]]], dtype=torch.float64)
        torch.testing.assert_close(_top1(logits), torch.tensor([[0, 1, 0]]))

    def test_contrast_is_negative_error_did_and_bootstrap_keeps_pairs(self):
        metrics = np.zeros((3, 3, 2, 3, 2))
        metrics[:, :, :, 0, 1] = [[[5, 2], [4, 2], [6, 4]],
                                   [[4, 3], [6, 4], [8, 6]],
                                   [[7, 4], [10, 6], [11, 7]]]
        effects = paired_effects(metrics)
        np.testing.assert_array_equal(effects['interaction'], [-1, 1, 1])
        np.testing.assert_array_equal(effects['ternary_delta_gain'], [2, 2, 4])
        np.testing.assert_array_equal(effects['ternary_over_unsigned_delta'], [2, 2, 1])
        stats = bootstrap(effects, 32, True, resamples=201)
        rng = np.random.default_rng(np.random.SeedSequence([2027, 32, 1]))
        rows = rng.integers(3, size=(201, 3))
        for k, per_episode in effects.items():
            self.assertEqual(stats[k]['mean'], per_episode.mean())
            np.testing.assert_allclose(stats[k]['ci95'], np.quantile(per_episode[rows].mean(axis=-1), [.025, .975]))

    def test_batch_partition_does_not_change_episode_metrics(self):
        episodes = generate_episodes(8, True, 3)
        one, many = measure(episodes, batch_size=1), measure(episodes, batch_size=2)
        for k, values in one.items():
            np.testing.assert_allclose(values, many[k], atol=1e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
