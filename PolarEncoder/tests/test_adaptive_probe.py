from copy import deepcopy
import unittest

import torch

from polarenc.adaptive_probe import _fixtures, _rate_counts, _replay_check, _verify_vjp, require_complete


class TestAdaptiveSmoke(unittest.TestCase):
    def test_fixed_synthetic_fixture_contains_pad_and_legal_ids(self):
        a, pin_a = _fixtures(19)
        b, pin_b = _fixtures(19)
        self.assertEqual(pin_a, pin_b)
        self.assertTrue(torch.equal(a.train.tokens, b.train.tokens))
        self.assertEqual(a.train.tokens.shape, (32, 12))
        self.assertEqual(a.valid.tokens.shape, (16, 12))
        self.assertEqual(a.calibration.tokens.shape, (8, 12))
        self.assertTrue(torch.equal(a.train.mask, a.train.tokens.ne(0)))
        self.assertTrue(bool((a.train.tokens[a.train.mask] >= 2).all()))
        self.assertTrue(bool((a.train.tokens < 19).all()))
        self.assertEqual(a.train.labels.bincount().tolist(), [16, 16])
        with self.assertRaises(ValueError):
            _fixtures(2)

    def test_analytic_vjp_covers_signed_event_and_combined_grad(self):
        self.assertTrue(_verify_vjp(torch.device('cpu')))

    def test_rate_gate_distinguishes_valid_tokens_from_elements(self):
        raw = torch.tensor([[[[1, -1], [0, 0]]]])
        deep = torch.tensor([[[[0, 1], [0, 0]]]])
        mask = torch.tensor([[True, False]])
        info = {'embed': dict(denominator=1, pos=torch.tensor([[1, 0]]), neg=torch.tensor([[0, 1]]),
                              event=torch.tensor([[1, 1]])),
                'deep': dict(denominator=1, codes=deep, event=torch.tensor([[0, 1]]))}
        row = _rate_counts(info, raw, mask)
        self.assertEqual((row['valid_tokens'], row['denominator'], row['event'], row['deep_event']), (1, 2, [2], [1]))
        info['deep']['denominator'] = 2
        with self.assertRaises(AssertionError):
            _rate_counts(info, raw, mask)

    def test_replay_ignores_elapsed_time_not_optimizer_or_rng(self):
        old = dict(model={'p': torch.ones(1)}, optimizer={'step': torch.tensor(4)}, rng={'cuda': torch.arange(2)},
                   best={'epoch': 1}, epoch=1, next_batch=0, completed_steps=4, accumulator={}, calibration={},
                   params=7, complete=True, history=[dict(epoch=1, elapsed_seconds=1., valid={'n': 3})])
        resumed = deepcopy(old)
        resumed['history'][0]['elapsed_seconds'] = 98.
        self.assertTrue(all(_replay_check(old, resumed).values()))
        resumed['optimizer']['step'].add_(1)
        with self.assertRaisesRegex(AssertionError, 'Interrupted UA'):
            _replay_check(old, resumed)

    def test_matrix_gate_rejects_missing_arm_and_partial_step(self):
        keys = ('FS', 'FA', 'US', 'UA')
        c = dict(complete=True, completed_steps=4, next_batch=0, best={'epoch': 1})
        require_complete({a: c for a in keys}, 4, expected_cells=keys)
        for incomplete in ({a: c for a in keys[:-1]},
                           {a: c if a != 'UA' else dict(c, next_batch=1) for a in keys}):
            with self.assertRaisesRegex(ValueError, 'panel must not be opened'):
                require_complete(incomplete, 4, expected_cells=keys)
