"""Acceptance checks for the exact B3-P single-channel probe."""

import unittest
from fractions import Fraction as F
from itertools import product

from ptc_lif.shd_b3_probe import ProbeStep, trace


class B3ProbeTests(unittest.TestCase):
    def test_standard_soft_reset_protocol_trajectories_agree_step_by_step(self):
        cases = (
            (
                (F(9, 8), F(69, 64)),
                (
                    ProbeStep(F(9, 8), F(5, 8), F(9, 8), 1, F(1, 8)),
                    ProbeStep(F(69, 64), F(7, 8), F(19, 16), 1, F(3, 16)),
                ),
            ),
            (
                (F(-9, 8), F(-69, 64)),
                (
                    ProbeStep(F(-9, 8), F(5, 8), F(-9, 8), -1, F(-1, 8)),
                    ProbeStep(F(-69, 64), F(3, 8), F(-9, 8), -1, F(-1, 8)),
                ),
            ),
        )
        for currents, expected in cases:
            for gate in ("spike", "residual"):
                with self.subTest(currents=currents, gate=gate):
                    self.assertEqual(trace(currents, gate=gate), expected)

    def test_separating_reset_matches_both_protocol_rows_exactly(self):
        cases = (
            (1, "spike", F(7, 8), F(62, 64), 0, F(31, 32)),
            (1, "residual", F(3, 8), F(66, 64), 1, F(-7, 32)),
            (-1, "spike", F(3, 8), F(-66, 64), -1, F(7, 32)),
            (-1, "residual", F(7, 8), F(-62, 64), 0, F(-31, 32)),
        )
        for sign, gate, beta, u, spike, v in cases:
            with self.subTest(sign=sign, gate=gate):
                first, second = F(sign * 9, 8), F(sign * 69, 64)
                self.assertEqual(
                    trace((first, second), gate=gate, reset="separating"),
                    (
                        ProbeStep(first, F(5, 8), first, sign, F(-sign, 8)),
                        ProbeStep(second, beta, u, spike, v),
                    ),
                )

    def test_nonzero_voltage_after_silence_uses_silent_rate_in_both_rules(self):
        for reset, reset_size in (("standard", F(1)), ("separating", F(5, 4))):
            for sign, gate in product((1, -1), ("spike", "residual")):
                with self.subTest(reset=reset, sign=sign, gate=gate):
                    first, second = F(sign, 2), F(sign * 11, 16)
                    self.assertEqual(
                        trace((first, second), gate=gate, reset=reset),
                        (
                            ProbeStep(first, F(5, 8), first, 0, first),
                            ProbeStep(second, F(5, 8), F(sign), sign, sign * (1 - reset_size)),
                        ),
                    )

    def test_zero_residual_after_firing_erases_gate_effect(self):
        for reset, reset_size in (("standard", F(1)), ("separating", F(5, 4))):
            for sign, spike_beta in ((1, F(7, 8)), (-1, F(3, 8))):
                with self.subTest(reset=reset, sign=sign):
                    first, second = sign * reset_size, F(sign * 3, 4)
                    spike_trace = trace((first, second, 0), gate="spike", reset=reset)
                    residual_trace = trace((first, second, 0), gate="residual", reset=reset)
                    self.assertEqual(
                        spike_trace[0], ProbeStep(first, F(5, 8), first, sign, F(0))
                    )
                    self.assertEqual(spike_trace[0], residual_trace[0])
                    self.assertEqual(spike_trace[1], ProbeStep(second, spike_beta, second, 0, second))
                    self.assertEqual(
                        residual_trace[1], ProbeStep(second, F(5, 8), second, 0, second)
                    )
                    self.assertEqual(spike_trace[2], residual_trace[2])

    def test_thresholds_are_inclusive_at_both_signs_without_rounding(self):
        epsilon = F(1, 10**30)
        for sign, gate, reset in product(
            (1, -1), ("spike", "residual"), ("standard", "separating")
        ):
            with self.subTest(sign=sign, gate=gate, reset=reset):
                for magnitude, expected_spike in ((1 - epsilon, 0), (1, sign), (1 + epsilon, sign)):
                    step, = trace((sign * magnitude,), gate=gate, reset=reset)
                    self.assertEqual(step.pre_reset, sign * magnitude)
                    self.assertIsInstance(step.pre_reset, F)
                    self.assertEqual(step.spike, expected_spike)

    def test_standard_reset_keeps_state_trajectories_equal_on_a_signed_grid(self):
        grid = (F(-3, 2), -1, F(-1, 2), 0, F(1, 2), 1, F(3, 2))
        for currents in product(grid, repeat=3):
            with self.subTest(currents=currents):
                spike_trace = trace(currents, gate="spike")
                residual_trace = trace(currents, gate="residual")
                for spike_step, residual_step in zip(spike_trace, residual_trace):
                    self.assertEqual(spike_step.pre_reset, residual_step.pre_reset)
                    self.assertEqual(spike_step.spike, residual_step.spike)
                    self.assertEqual(spike_step.post_reset, residual_step.post_reset)
                    self.assertGreaterEqual(spike_step.spike * spike_step.post_reset, 0)

    def test_rejects_floating_point_currents(self):
        with self.assertRaisesRegex(TypeError, "integers or Fractions"):
            trace((1.0,), gate="spike")


if __name__ == "__main__":
    unittest.main()
