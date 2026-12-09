"""Frozen A2 generator, aggregation, and statistical pairing acceptance fixtures."""

import unittest

import numpy as np

from ptc_lif import fast_weights_a2_data as data
from ptc_lif import fast_weights_a2_stats as stats


class A2GeneratorTests(unittest.TestCase):
    def test_schedule_and_batch_split_do_not_change_episodes(self):
        for n in (8, 32, 128):
            ids = [0, 1, 17, 1023, 2047]
            whole = data.generate(n, ids, 20262021)
            reversed_rows = data.generate(n, ids[::-1], 20262021)
            parts = [data.generate(n, part, 20262021) for part in (ids[:2], ids[2:])]
            data.validate(whole, n)
            for key in whole:
                if key not in ('logical_id', 'group', 'pair_id'):
                    np.testing.assert_array_equal(whole[key], reversed_rows[key][::-1])
                    np.testing.assert_array_equal(whole[key], np.concatenate([part[key] for part in parts]))
            for geometry in data.GEOMETRIES:
                for encoding in data.ENCODINGS:
                    keys = whole[f'keys_{geometry}']
                    hist = data.geometry(data.gram8(keys, encoding), geometry, encoding, whole['same'])
                    np.testing.assert_array_equal(hist['all_signed'].sum(axis=1), n * (n - 1) // 2)
                    np.testing.assert_array_equal(hist['paired_signed'].sum(axis=1), n // 2)

    def test_geometry_templates_labels_order_and_matching_raw_inputs(self):
        n, h, m = 8, 1, 4
        result = data.episode(n, h)
        g, label_rng, order_rng = (np.random.default_rng(np.random.SeedSequence([20262021, n, h, s]))
                                   for s in range(3))
        same = set(g.permutation(m)[:2].tolist())
        self.assertEqual(set(np.flatnonzero(result['same'])), same)
        for i in range(m):
            a, b = g.permutation(64)[:16].reshape(2, 8)
            np.testing.assert_array_equal(np.flatnonzero(result['keys_low0'][i] == 1), sorted(a[:4]))
            np.testing.assert_array_equal(np.flatnonzero(result['keys_low0'][i + m] == -1), sorted(b[4:]))
            positive = [a[0], a[1], b[2], b[3]] if i in same else [a[4], a[5], b[2], b[3]]
            np.testing.assert_array_equal(np.flatnonzero(result['keys_mixed4'][i + m] == 1), sorted(positive))
        labels = label_rng.integers(0, 16, size=n, dtype=np.int64)
        offset = label_rng.integers(1, 16, size=m, dtype=np.int64)
        np.testing.assert_array_equal(result['initial'], labels)
        np.testing.assert_array_equal(result['rewritten'], (labels[m:] + offset) % 16)
        for block in ('r0', 'o0', 'r1'):
            np.testing.assert_array_equal(result[f'perm_{block}'], order_rng.permutation(m))
        for order in data.ORDERS:
            events = list(zip(result[f'ids_{order}'], result[f'labels_{order}']))
            if order == 'early':
                reference = sorted(events)
            else:
                self.assertEqual(sorted(events), reference)
            raw, ids, values, target = result['keys_mixed4'], result[f'ids_{order}'], result[f'labels_{order}'], result['target']
            self.assertEqual(data.input_fingerprint(raw, ids, values, target),
                             data.input_fingerprint(raw.copy(), ids.copy(), values.copy(), target.copy()))
            self.assertNotEqual(data.input_fingerprint(raw, ids, values, target),
                                data.input_fingerprint(result['keys_low0'], ids, values, target))

    def test_duplicate_raw_key_is_rejected_but_not_an_encoded_collision(self):
        arrays = data.generate(8, [0], 20262021)
        arrays['keys_low0'][0, 7] = arrays['keys_low0'][0, 0]
        with self.assertRaisesRegex(ValueError, 'duplicate raw key'):
            data.validate(arrays, 8)
        keys = np.zeros((1, 2, 64), dtype=np.int8)
        keys[0, :, :4] = 1
        keys[0, 0, 4:8] = keys[0, 1, 8:12] = -1
        self.assertEqual(int(data.gram8(keys, 'binary')[0, 0, 1]), 8)
        self.assertEqual(int(data.gram8(keys, 'ternary')[0, 0, 1]), 4)


class A2StatisticsTests(unittest.TestCase):
    def test_bootstrap_multiplicities_agree_with_direct_paired_index_means(self):
        spec = {'seed': 20262022, 'replicates': 521}
        rng = np.random.default_rng(np.random.SeedSequence([spec['seed'], 32]))
        x = np.array([[1., 0.], [1., .25], [1., .5], [0., 1.], [0., .25]])
        diff = x[:, 0] - x[:, 1]
        a = np.column_stack([x, diff])
        idx = rng.integers(0, len(a), size=(spec['replicates'], len(a)), dtype=np.int64)
        direct = a[idx].mean(axis=1)
        for independent in (False, True):
            np.testing.assert_allclose(stats.bootstrap(a, 32, spec, independent=independent), direct, atol=1e-15, rtol=0)

    def test_decision_uses_strict_unrounded_lower_bound_and_the_right_group(self):
        config = [32, 'mixed4', 'late', 1.0]
        cfg = {'generator': {'episodes_per_load': 8}, 'bootstrap': {'seed': 20262022, 'replicates': 257,
               'alpha': .05, 'bonferroni_family': 3, 'quantile_method': 'linear'}, 'main': config, 'configs': [config],
               'decisions': [{'id': 'rewrite', 'metric': 'r_success', 'lhs': 'ternary_delta', 'rhs': 'ternary_add',
                              'threshold_pp': 5}, {'id': 'exactly_on_threshold', 'metric': 'o_top1',
                              'lhs': 'ternary_delta', 'rhs': 'ternary_add', 'threshold_pp': 0}]}
        # The actual frozen N=32 summary includes the other geometry/order combinations.
        cfg['configs'] += [[32, g, o, 1.0] for g, o in [('low0', 'early'), ('low0', 'late'), ('mixed4', 'early')]]
        profile = {}
        for c in cfg['configs']:
            for cell in stats.CELLS:
                k = stats.cell_id(c, cell)
                late = c[2] == 'late'
                fields = {k: np.zeros(8) for k in stats.DIRECT if late or not k.startswith(('o_pre_', 'o_delta_'))}
                fields.update({k: np.zeros(8, dtype=int) for metric, k in stats.RATE_COUNTS.items()
                               if late or metric != 'o_pre_top1'})
                fields.update(episode_id=np.arange(8), o_n=np.full(8, 16), r_n=np.full(8, 16),
                              o_top1_count=np.full(8, 8), r_success_count=np.full(8, 16 if cell == 'ternary_delta' and late else 12))
                if late:
                    fields['o_pre_top1_count'] = fields['o_top1_count'].copy()
                profile[k] = fields
        result = stats.statistical_summary(cfg, profile)
        independent = stats.statistical_summary(cfg, profile, independent=True)
        self.assertEqual(result, independent)
        self.assertEqual(result['decision']['rewrite']['bonferroni_ci_pp'], [25, 25])
        self.assertEqual(result['decision']['rewrite']['verdict'], 'pass')
        self.assertEqual(result['decision']['exactly_on_threshold']['verdict'], 'not_met')
        self.assertFalse(result['all_three_pass'])
        self.assertEqual(result['condition_contrasts']['late_minus_early/mixed4']['ternary_delta']['r_success']['estimate'], .25)


if __name__ == '__main__':
    unittest.main()
