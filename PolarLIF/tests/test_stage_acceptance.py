"""Independent acceptance tests for the two first-stage implementations."""

import math
import unittest

import torch

from ptc_lif.fast_weights import recall
from ptc_lif.neuron import PTCLIF


class StageAcceptanceTests(unittest.TestCase):
    def test_neuron_signed_surrogate_and_detached_paths(self):
        model = PTCLIF(1, 'polarity').double()
        with torch.no_grad():
            model.a.zero_()
            model.f.zero_()
            model.d.fill_(math.log(3))  # beta(+1) = 3/4; beta(-1) = 1/4
        currents = torch.tensor(
            [[[1.25], [-1.25]], [[0.0], [0.0]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        trace = model(currents)
        torch.testing.assert_close(trace.spikes[0], currents.new_tensor([[1.0], [-1.0]]))
        (local,) = torch.autograd.grad(trace.spikes[0].sum(), currents, retain_graph=True)
        torch.testing.assert_close(local[0], torch.full_like(currents[0], 0.5))
        torch.testing.assert_close(local[1], torch.zeros_like(currents[1]))

        # With neither gate selection nor reset differentiated through the spike,
        # the derivative from V_2 to I_1 equals the chosen retention exactly.
        grad, delta = torch.autograd.grad(trace.post_reset[1].sum(), (currents, model.d))
        expected = currents.new_tensor([[[0.75], [0.25]], [[1.0], [1.0]]])
        torch.testing.assert_close(grad, expected)
        torch.testing.assert_close(delta, currents.new_tensor([3 / 32]))

    def test_delta_negative_overlap_and_write_order(self):
        keys = torch.tensor([[1, 1, 1], [1, -1, -1]])  # normalized dot = -1/3
        values = torch.eye(2, dtype=torch.float64)
        forward = recall(keys, values, keys, encoding='ternary', rule='delta')
        reverse = recall(keys.flip(0), values.flip(0), keys,
                         encoding='ternary', rule='delta')
        torch.testing.assert_close(forward, values.new_tensor([[8 / 9, -1 / 3], [0, 1]]))
        torch.testing.assert_close(reverse, values.new_tensor([[1, 0], [-1 / 3, 8 / 9]]))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_runs_both_modules(self):
        model = PTCLIF(2, 'event').double()
        currents = torch.tensor(
            [[[1.25, -1.25]], [[0.0, 0.0]], [[0.6, -0.6]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        cpu = model(currents)
        gpu_input = currents.detach().cuda().requires_grad_()
        gpu = model.cuda()(gpu_input)
        for field in ('pre_reset', 'post_reset', 'spikes'):
            out = getattr(gpu, field)
            self.assertTrue(out.is_cuda)
            torch.testing.assert_close(out.cpu(), getattr(cpu, field))
        derivative, = torch.autograd.grad(gpu.post_reset[-1].sum(), gpu_input)
        self.assertTrue(bool(torch.isfinite(derivative).all()))

        keys = torch.tensor([[1, -1, 0], [1, 0, -1]])
        values = torch.eye(2, dtype=torch.float64)
        for encoding in ('binary', 'ternary'):
            for rule in ('add', 'delta'):
                with self.subTest(encoding=encoding, rule=rule):
                    expected = recall(keys, values, keys, encoding=encoding, rule=rule)
                    actual = recall(keys.cuda(), values.cuda(), keys.cuda(),
                                    encoding=encoding, rule=rule)
                    self.assertTrue(actual.is_cuda)
                    torch.testing.assert_close(actual.cpu(), expected)


if __name__ == '__main__':
    unittest.main()
