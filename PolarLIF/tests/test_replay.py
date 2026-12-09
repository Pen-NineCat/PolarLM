"""Synthetic checks for the fixed-state polarity intervention."""

import copy
import math
import unittest

import torch

from ptc_lif.neuron import PTCLIF
from ptc_lif.replay import replay_one_step


def _neuron(*, reset="soft", d=None):
    neuron = PTCLIF(1, "polarity", reset=reset).double()
    with torch.no_grad():
        neuron.a.fill_(-math.log(3))
        neuron.f.fill_(math.log(3))
        neuron.d.fill_(math.log(3) if d is None else d)
    # Silence: beta=1/4. After a spike: beta_on=3/4 (+) or 1/4 (-), beta_off=1/2.
    return neuron


def _crossing_currents():
    return torch.tensor(
        [[1.5, -1.5, 0.5, 1.5], [11 / 16, -3 / 4, 7 / 8, 3 / 4]], dtype=torch.float64
    ).unsqueeze(-1)


class StepReplayTests(unittest.TestCase):
    def assert_exact(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_analytic_signed_crossings_and_silence(self):
        neuron = _neuron()
        currents = _crossing_currents()
        original = neuron(currents)
        replay = replay_one_step(neuron, currents, original)

        answers = {
            "prev_voltage": [1 / 2, -1 / 2, 1 / 2, 1 / 2],
            "prev_spike": [1.0, -1, 0, 1],
            "retained_on": [3 / 8, -1 / 8, 1 / 8, 3 / 8],
            "retained_off": [1 / 4, -1 / 4, 1 / 8, 1 / 4],
            "delta_u": [1 / 8, 1 / 8, 0, 1 / 8],
            "pre_reset_off": [15 / 16, -1, 1, 1],
            "spikes_off": [0.0, -1, 1, 1],
        }
        self.assertEqual(replay._fields, tuple(answers))
        for name, field in zip(replay._fields, replay):
            with self.subTest(field=name):
                self.assertEqual(field.shape, currents.shape)
                torch.testing.assert_close(
                    field[1, :, 0], currents.new_tensor(answers[name]), rtol=0, atol=1e-15
                )
        self.assert_exact(original.spikes[1, :, 0], currents.new_tensor([1, 0, 1, 1]))
        self.assert_exact(replay.spikes_off[1, :, 0], currents.new_tensor([0, -1, 1, 1]))
        self.assert_exact(replay.delta_u[1, 2:], currents.new_tensor([[0], [1 / 8]]))
        for field in replay[:5]:
            self.assert_exact(field[0], torch.zeros_like(currents[0]))
        self.assert_exact(replay.pre_reset_off[0], currents[0])
        self.assert_exact(replay.spikes_off[0], original.spikes[0])

    def test_delta_is_not_rounded_away_by_adding_current(self):
        # Saturation gives exact FP32 rates of 1 (on) and 1/2 (off).
        neuron = _neuron(d=100).float()
        currents = torch.tensor([[1.5], [2**24]], dtype=torch.float32)
        original = neuron(currents)
        replay = replay_one_step(neuron, currents, original)
        self.assert_exact(original.pre_reset, replay.pre_reset_off)
        self.assert_exact(replay.delta_u, currents.new_tensor([[0], [1 / 4]]))

    def test_one_step_never_feeds_off_history_back(self):
        currents = torch.tensor([[1.5], [11 / 16], [13 / 16]], dtype=torch.float64)
        neuron = _neuron()
        original = neuron(currents)
        closed_neuron = copy.deepcopy(neuron)
        with torch.no_grad():
            closed_neuron.d.zero_()
        closed = closed_neuron(currents)
        replay = replay_one_step(neuron, currents, original)

        self.assert_exact(replay.pre_reset_off[:2], closed.pre_reset[:2])
        self.assert_exact(replay.prev_voltage[2], currents.new_tensor([1 / 16]))
        self.assert_exact(replay.prev_spike[2], currents.new_tensor([1]))
        self.assert_exact(replay.pre_reset_off[2], currents.new_tensor([27 / 32]))
        self.assert_exact(closed.pre_reset[2], currents.new_tensor([67 / 64]))
        self.assert_exact(replay.spikes_off[2], currents.new_tensor([0]))
        self.assert_exact(closed.spikes[2], currents.new_tensor([1]))

    def test_zero_d_and_hard_reset_are_null(self):
        currents = _crossing_currents()
        for neuron in (_neuron(d=0), _neuron(reset="hard")):
            with self.subTest(reset=neuron.reset):
                original = neuron(currents)
                replay = replay_one_step(neuron, currents, original)
                self.assertTrue((replay.prev_spike == 1).any())
                self.assertTrue((replay.prev_spike == -1).any())
                self.assertTrue((replay.retained_on != 0).any())
                self.assert_exact(replay.retained_on, replay.retained_off)
                self.assert_exact(replay.delta_u, torch.zeros_like(currents))
                self.assert_exact(replay.pre_reset_off, original.pre_reset)
                self.assert_exact(replay.spikes_off, original.spikes)

    def test_output_is_detached_and_replay_does_not_mutate_parameters(self):
        currents = _crossing_currents().requires_grad_()
        neuron = _neuron()
        original = neuron(currents)
        expected = [(param.detach().clone(), param._version) for param in neuron.parameters()]
        replay = replay_one_step(neuron, currents, original)

        for field in replay:
            self.assertFalse(field.requires_grad)
            self.assertIsNone(field.grad_fn)
        for param, (value, version) in zip(neuron.parameters(), expected):
            self.assertTrue(param.requires_grad)
            self.assertIsNone(param.grad)
            self.assertEqual(param._version, version)
            self.assert_exact(param, value)
        self.assertIsNone(currents.grad)
        self.assertIsNotNone(original.pre_reset.grad_fn)

    def test_empty_sequence_has_same_shape_and_no_grad(self):
        neuron = _neuron()
        currents = torch.empty((0, 2, 1), dtype=torch.float64, requires_grad=True)
        replay = replay_one_step(neuron, currents, neuron(currents))
        for field in replay:
            self.assert_exact(field, currents)
            self.assertFalse(field.requires_grad)

    def test_rejects_non_polarity_and_one_ulp_factual_mismatch(self):
        currents = _crossing_currents()
        for variant in ("shared", "event", "magnitude"):
            with self.subTest(variant=variant):
                neuron = PTCLIF(1, variant).double()
                with self.assertRaisesRegex(ValueError, "polarity"):
                    replay_one_step(neuron, currents, neuron(currents))

        neuron = _neuron()
        original = neuron(currents)
        bad = original.pre_reset.detach().clone()
        bad[-1, -1, 0] = torch.nextafter(bad[-1, -1, 0], bad.new_tensor(float("inf")))
        with self.assertRaisesRegex(ValueError, "exactly reconstruct original.pre_reset"):
            replay_one_step(neuron, currents, original._replace(pre_reset=bad))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_fp32_exact_reconstruction_with_strided_currents(self):
        generator = torch.Generator().manual_seed(2026)
        neuron = PTCLIF(17, "polarity").cuda()
        with torch.no_grad():
            for param in neuron.parameters():
                param.copy_(torch.randn(param.shape, generator=generator))
        currents = torch.randn((19, 17, 7), generator=generator).cuda().transpose(1, 2)
        original = neuron(currents)
        replay = replay_one_step(neuron, currents, original)
        self.assert_exact(replay.retained_on + currents, original.pre_reset)
        self.assert_exact(replay.retained_off + currents, replay.pre_reset_off)
        self.assert_exact(replay.prev_voltage[1:], original.post_reset[:-1])
        self.assert_exact(replay.prev_spike[1:], original.spikes[:-1])
        self.assertTrue((replay.delta_u != 0).any())


if __name__ == "__main__":
    unittest.main()
