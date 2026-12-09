"""B5-0: synthetic gate identification, trajectory and FP32 BPTT checks."""

import hashlib
from itertools import product
import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from ptc_lif.shd_b5_model import (
    B5Classifier, B5Neuron, SIGNED_GATES, TEST_SPLIT_TAG, TRAIN_SPLIT_TAG, make_masks,
)
from ptc_lif.shd_train import RunConfig, _Classifier


def _logit(rate):
    return math.log(rate / (1 - rate))


def _set_rates(neuron, *, plus, minus=None):
    """Set scalar silent logit to zero and set the appropriate firing logits."""
    with torch.no_grad():
        neuron.a.zero_()
        if minus is None:
            neuron.f.fill_(_logit(plus))
        else:
            neuron.f.fill_((_logit(plus) + _logit(minus)) / 2)
            neuron.d.fill_((_logit(plus) - _logit(minus)) / 2)


def _set_nontied_logits(neuron):
    with torch.no_grad():
        for parameter, start, end in zip(neuron.parameters(), (-.8, .4, -.65), (1.4, -.25, .45)):
            parameter.copy_(torch.linspace(start, end, neuron.channels, out=torch.empty_like(parameter)))


def _eval_and_grad(neuron, sample_currents, mask, *, reference=False):
    x = sample_currents.detach().requires_grad_()
    trace = _reference(neuron, x, mask) if reference else neuron(x, mask)
    pre, post, spikes = trace
    weight = torch.linspace(-.5, 1, spikes.numel(), device=x.device, dtype=x.dtype).reshape_as(spikes)
    loss = (spikes * weight).sum() + .25 * pre.square().sum() + .125 * post.square().sum()
    return trace, torch.autograd.grad(loss, (x, *neuron.parameters()))


def _reference(neuron, currents, mask):
    """Literal B5 equations, including the detached reset correction and surrogate."""
    v = torch.zeros_like(currents[0])
    s = torch.zeros_like(v)
    pre, post, spikes = [], [], []
    for t, current in enumerate(currents):
        b = s.abs()
        logit = neuron.a if neuron.f is None else neuron.a + neuron.f * b
        if neuron.gate == "spike_sign":
            logit = logit + neuron.d * (v.detach() != 0) * s
        elif neuron.gate == "residual_sign":
            logit = logit + neuron.d * b * v.detach().sign()
        u = logit.sigmoid() * v + current
        raw = u.detach()
        s = (raw >= 1).to(u.dtype) - (raw <= -1).to(u.dtype)
        slope = (1 - 2 * (raw - 1).abs()).clamp_min(0) + (1 - 2 * (raw + 1).abs()).clamp_min(0)
        e = u - s
        q = 1 if mask is None else 1 - 2 * mask[t] * s.abs()
        v = e + ((q - 1) * e).detach()
        pre.append(u)
        post.append(v)
        spikes.append(s + slope * (u - raw))
    return tuple(torch.stack(field) for field in (pre, post, spikes))


class MaskTests(unittest.TestCase):
    def test_fixed_rule_layout_split_and_id_order(self):
        masks = make_masks(np.array([7, 42, 7], dtype=np.int64), split_tag=TRAIN_SPLIT_TAG)
        self.assertEqual(masks.shape, (3, 140, 128))
        self.assertEqual(masks.dtype, np.uint8)
        self.assertTrue(masks.flags.c_contiguous)
        np.testing.assert_array_equal(np.unique(masks), [0, 1])
        self.assertEqual(hashlib.sha256(masks.tobytes()).hexdigest(),
                         "001385ee2803460211bf6b09768c99365c86bef19d7020377d12ed96804364ae")
        np.testing.assert_array_equal(masks, make_masks([42, 7], split_tag=0)[[1, 0, 1]])
        np.testing.assert_array_equal(masks[1:2], make_masks([42], split_tag=0))
        self.assertFalse(np.array_equal(masks, make_masks([7, 42, 7], split_tag=TEST_SPLIT_TAG)))
        self.assertEqual(make_masks([], split_tag=0, steps=2, channels=3).shape, (0, 2, 3))
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261207, 1, 42])))
        np.testing.assert_array_equal(make_masks([42], split_tag=1, steps=5, channels=3)[0],
                                      rng.integers(0, 2, size=(5, 3), dtype=np.uint8))

    def test_reject_non_integer_ids_or_ambiguous_splits(self):
        for ids in ([-1], [1.5], [True], [[0]], np.array([2**63], dtype=np.uint64)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                make_masks(ids, split_tag=0)
        for split in (-1, 2, True, 0.0):
            with self.subTest(split=split), self.assertRaises(ValueError):
                make_masks([0], split_tag=split)


class B5NeuronTests(unittest.TestCase):
    def assert_fields_close(self, left, right, *, rtol=0, atol=0):
        for field, a, b in zip(("pre_reset", "post_reset", "spikes"), left, right):
            with self.subTest(field=field):
                torch.testing.assert_close(a, b, rtol=0 if field == "spikes" else rtol,
                                           atol=0 if field == "spikes" else atol)

    def test_two_step_routing_truth_and_capacity(self):
        s = torch.tensor([1., 1., -1., -1.], dtype=torch.float64)
        r = torch.tensor([1., -1., 1., -1.], dtype=torch.float64)
        x = torch.stack((1.5 * s, (11 / 16) * r)).unsqueeze(-1)
        mask = torch.stack((s != r, torch.zeros_like(s, dtype=torch.bool))).unsqueeze(-1)
        for teacher_gate, teacher_sign in zip(SIGNED_GATES, (s, r)):
            labels = teacher_sign > 0
            teacher = B5Neuron(1, teacher_gate, "mixed").double()
            _set_rates(teacher, plus=7 / 8, minus=3 / 8)
            trace = teacher(x, mask)
            torch.testing.assert_close(trace.spikes[0, :, 0], s, rtol=0, atol=0)
            torch.testing.assert_close(trace.post_reset[0, :, 0], r / 2, rtol=0, atol=0)
            torch.testing.assert_close(trace.pre_reset[1, :, 0], r * torch.where(labels, 9 / 8, 7 / 8),
                                       rtol=0, atol=1e-15)
            self.assertTrue(torch.equal(trace.spikes[1, :, 0] != 0, labels))

            # Within any branch, |U_1| = beta/2 + 11/16. One binary
            # firing decision per branch exhausts the possibilities. Both
            # choices are attained by using one of these two rates.
            for gate in (*SIGNED_GATES, "event"):
                with self.subTest(teacher=teacher_gate, candidate=gate):
                    candidate = B5Neuron(1, gate, "mixed").double()
                    groups = 1 if gate == "event" else 2
                    scores = []
                    for rates in product((3 / 8, 7 / 8), repeat=groups):
                        _set_rates(candidate, plus=rates[0], minus=rates[1] if groups == 2 else None)
                        predicted = candidate(x, mask).spikes[1, :, 0] != 0
                        scores.append((predicted == labels).sum().item())
                    self.assertEqual(max(scores), 4 if gate == teacher_gate else 2)

    def _check_standard_alignment(self, device):
        currents = torch.tensor([
            [1., -1., 1.5, -1.5, .5, -.5],
            [.95, -.95, .68, -.68, .6, -.6],
            [.9, -1., -.2, .24, -.74, .72],
            [.3, -.5, -.72, .8, -.36, .41],
        ], dtype=torch.float32, device=device).unsqueeze(-1)
        sign = B5Neuron(1, "spike_sign", "standard").to(device)
        with torch.no_grad():
            sign.a.fill_(.2)
            sign.f.fill_(.8)
            sign.d.fill_(.65)
        reference, gradients = _eval_and_grad(sign, currents, None)
        self.assertTrue(torch.equal(reference.spikes[0, :2, 0], currents[0, :2, 0]))
        self.assertEqual(torch.count_nonzero(reference.post_reset[0, :2]).item(), 0)
        for gate, reset in product(SIGNED_GATES, ("standard", "mixed")):
            with self.subTest(device=device, gate=gate, reset=reset):
                model = B5Neuron(1, gate, reset).to(device)
                model.load_state_dict(sign.state_dict())
                mask = None if reset == "standard" else torch.zeros_like(currents, dtype=torch.bool)
                actual, actual_grads = _eval_and_grad(model, currents, mask)
                self.assert_fields_close(actual, reference)
                for grad, expected in zip(actual_grads, gradients):
                    torch.testing.assert_close(grad, expected, rtol=0, atol=0)

        # At exactly +/-1, the current derivative on the next step uses the
        # EVENT retention, not a signed rate, through a unit reset VJP.
        y = currents[:2, :2].detach().requires_grad_()
        expected = (sign.a + sign.f).sigmoid().detach().expand_as(y[0])
        for gate in SIGNED_GATES:
            grad, = torch.autograd.grad(sign(y, gate=gate).pre_reset[1].sum(), y)
            torch.testing.assert_close(grad[0], expected, rtol=0, atol=0)
            torch.testing.assert_close(grad[1], torch.ones_like(expected), rtol=0, atol=0)

    def test_standard_forward_and_proxy_backward_exact_including_zero(self):
        self._check_standard_alignment("cpu")

    def test_all_mirrored_equivalence_and_nonfiring_invariance(self):
        x = torch.tensor([[1.5, -1.5, 1., -1., .75, -.75],
                          [.2, -.2, .9, -.9, .3, -.3],
                          [.95, -.95, .1, -.1, -.75, .75],
                          [.25, -.25, .1, -.1, -.1, .1]]).unsqueeze(-1)
        mask = torch.ones_like(x, dtype=torch.bool)
        spike = B5Neuron(1, "spike_sign", "mixed")
        residual = B5Neuron(1, "residual_sign", "mixed")
        _set_rates(spike, plus=7 / 8, minus=3 / 8)
        _set_rates(residual, plus=3 / 8, minus=7 / 8)
        reference = spike(x, mask)
        self.assert_fields_close(reference, residual(x, mask))
        self.assert_fields_close(reference, spike(x, mask.to(dtype=torch.uint8)))
        fired = reference.spikes != 0
        torch.testing.assert_close(reference.post_reset[fired],
                                   -(reference.pre_reset - reference.spikes)[fired], rtol=0, atol=0)
        torch.testing.assert_close(reference.post_reset[~fired], reference.pre_reset[~fired], rtol=0, atol=0)
        self.assertTrue(bool((fired & (reference.post_reset != 0)).any()))
        self.assertTrue(bool((~fired & (reference.post_reset != 0)).any()))

    def test_mirror_identity_vjp_and_finite_extreme_forward(self):
        neuron = B5Neuron(1, "shared", "mixed")
        with torch.no_grad():
            neuron.a.zero_()  # beta = 1/2
        x = torch.tensor([[1.5, -1.5], [-.75, .75]]).unsqueeze(-1).requires_grad_()
        trace = neuron(x, torch.ones_like(x, dtype=torch.bool))
        torch.testing.assert_close(trace.spikes[1], torch.tensor([[-1.], [1.]]), rtol=0, atol=0)
        grad, = torch.autograd.grad(trace.spikes[1].sum(), x)
        torch.testing.assert_close(grad, x.new_tensor([[[.5], [.5]], [[1.], [1.]]]), rtol=0, atol=0)

        huge = x.new_tensor([[torch.finfo(x.dtype).max]])
        extreme = neuron(huge, torch.ones_like(huge, dtype=torch.bool))
        torch.testing.assert_close(extreme.post_reset, -huge, rtol=0, atol=0)

    def test_event_and_shared_forward_reductions_at_tied_logits(self):
        g = torch.Generator().manual_seed(20261207)
        x = torch.randn(14, 3, 2, generator=g)
        x[0] = x.new_tensor([[1., -1.], [1.5, -1.25], [.75, -.5]])
        mask = torch.from_numpy(make_masks([7, 6, 3], split_tag=0, steps=14, channels=2)).transpose(0, 1)
        for reset in ("standard", "mixed"):
            models = {gate: B5Neuron(2, gate, reset) for gate in ("shared", "event", *SIGNED_GATES)}
            this_mask = None if reset == "standard" else mask
            shared = models["shared"](x, this_mask)
            for gate in ("event", *SIGNED_GATES):
                self.assert_fields_close(models[gate](x, this_mask), shared)
            with torch.no_grad():
                for gate in ("event", *SIGNED_GATES):
                    models[gate].f.copy_(x.new_tensor([-.6, .7]))
            event = models["event"](x, this_mask)
            self.assertFalse(torch.equal(event.pre_reset[1], shared.pre_reset[1]))
            for gate in SIGNED_GATES:
                self.assert_fields_close(models[gate](x, this_mask), event)

    def test_replay_gate_override_and_fixed_state_retention(self):
        neuron = B5Neuron(1, "spike_sign", "mixed")
        _set_rates(neuron, plus=7 / 8, minus=3 / 8)
        x = torch.tensor([[1.5, 1.5], [11 / 16, -11 / 16]]).unsqueeze(-1)
        mask = torch.tensor([[False, True], [False, False]]).unsqueeze(-1)
        trace = neuron(x, mask)
        alternative = neuron(x, mask, gate="residual_sign")
        expected = x.new_tensor([[[1.], [1.]], [[1.], [0.]]])
        self.assertTrue(torch.equal(alternative.spikes, expected))
        self.assertTrue(torch.equal(trace.spikes[1], x.new_tensor([[1.], [-1.]])))
        beta = neuron.retention(trace.spikes[0], trace.post_reset[0], gate="residual_sign")
        torch.testing.assert_close(beta * trace.post_reset[0] + x[1], alternative.pre_reset[1], rtol=0, atol=0)
        self.assertEqual(neuron.gate, "spike_sign")
        self.assert_fields_close(neuron(x, mask), trace)
        with self.assertRaises(ValueError):
            neuron(x, mask, gate="event")

    def _check_reference(self, device):
        generator = torch.Generator().manual_seed(49)
        cpu_currents = torch.randn(13, 5, 4, generator=generator)
        cpu_currents[0, :3] = torch.tensor([[1., -1., 1.5, -1.5], [.875, .95, -.875, -.95], [1.4, -1.6, 1.2, -1.3]])
        cpu_mask = torch.from_numpy(make_masks(range(5), split_tag=0, steps=13, channels=4)).transpose(0, 1).bool()
        cpu_mask[0, 0] = torch.tensor([False, True, False, True])
        currents, mask = cpu_currents.to(device), cpu_mask.to(device)
        for gate in ("shared", "event", *SIGNED_GATES):
            with self.subTest(gate=gate, device=device):
                model = B5Neuron(4, gate, "mixed")
                _set_nontied_logits(model)
                model.to(device)
                actual, gradients = _eval_and_grad(model, currents, mask)
                expected, expected_grads = _eval_and_grad(model, currents, mask, reference=True)
                self.assert_fields_close(actual, expected, rtol=0, atol=0)
                for grad, expected_grad in zip(gradients, expected_grads):
                    self.assertEqual(grad.dtype, torch.float32)
                    torch.testing.assert_close(grad, expected_grad, rtol=1e-6, atol=1e-6)
                if device == "cuda":
                    cpu_model = B5Neuron(4, gate, "mixed")
                    cpu_model.load_state_dict(model.state_dict())
                    cpu_trace, cpu_grad = _eval_and_grad(cpu_model, cpu_currents, cpu_mask)
                    self.assert_fields_close(tuple(t.cpu() for t in actual), cpu_trace, rtol=1e-6, atol=1e-6)
                    for grad, expected_grad in zip(gradients, cpu_grad):
                        torch.testing.assert_close(grad.cpu(), expected_grad, rtol=2e-5, atol=2e-5)

    def test_fp32_reference_trajectory_and_gradients(self):
        self._check_reference("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device not available")
    def test_cuda_fp32_reference_and_cpu_gpu_gradient_alignment(self):
        with torch.autocast(device_type="cuda", enabled=False):
            self._check_standard_alignment("cuda")
            self._check_reference("cuda")

    def test_mask_contract_and_empty_time(self):
        x = torch.zeros(2, 3, 1)
        mixed = B5Neuron(1, "event", "mixed")
        standard = B5Neuron(1, "event", "standard")
        with self.assertRaises(ValueError):
            mixed(x)
        with self.assertRaises(ValueError):
            mixed(x, torch.ones(3, 2, 1, dtype=torch.bool))
        with self.assertRaises(TypeError):
            mixed(x, torch.ones_like(x))
        with self.assertRaises(ValueError):
            standard(x, torch.zeros_like(x, dtype=torch.bool))
        self.assert_fields_close(mixed(x[:0], torch.zeros_like(x[:0], dtype=torch.bool)), standard(x[:0]))


class B5ClassifierTests(unittest.TestCase):
    def test_b1_initialization_parameter_counts_and_readout(self):
        variants = {"shared": 92308, "event": 92436, "spike_sign": 92564, "residual_sign": 92564}
        cfg = dict(seed=3, gain=4, channels=700, hidden=128, classes=20)
        b1 = _Classifier(RunConfig("event", **cfg))
        rng_before = torch.get_rng_state()
        for gate, count in variants.items():
            with self.subTest(gate=gate):
                net = B5Classifier(SimpleNamespace(gate=gate, reset="mixed", **cfg))
                torch.testing.assert_close(net.input.weight, b1.input.weight, rtol=0, atol=0)
                torch.testing.assert_close(net.head.weight, b1.head.weight, rtol=0, atol=0)
                torch.testing.assert_close(net.head.bias, b1.head.bias, rtol=0, atol=0)
                expected_params = {"a": math.log(4)}
                if gate != "shared":
                    expected_params["f"] = 0.
                if gate in SIGNED_GATES:
                    expected_params["d"] = 0.
                self.assertEqual(set(dict(net.neuron.named_parameters())), set(expected_params))
                for name, value in expected_params.items():
                    parameter = getattr(net.neuron, name)
                    torch.testing.assert_close(parameter, torch.full_like(parameter, value), rtol=0, atol=0)
                self.assertEqual(sum(p.numel() for p in net.parameters()), count)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))

        x = torch.linspace(-.3, .6, 30).reshape(5, 2, 3)
        model = B5Classifier(SimpleNamespace(gate="spike_sign", reset="mixed", seed=3,
                                             gain=4, channels=3, hidden=4, classes=2))
        mask = torch.from_numpy(make_masks([3, 7], split_tag=0, steps=5, channels=4)).transpose(0, 1)
        currents, trace = model.trace(x, mask)
        logits, spikes = model(x, mask, return_spikes=True)
        torch.testing.assert_close(currents, model.input(x), rtol=0, atol=0)
        torch.testing.assert_close(spikes, trace.spikes, rtol=0, atol=0)
        torch.testing.assert_close(logits, model.head(trace.spikes.mean(dim=0)), rtol=0, atol=0)
        torch.testing.assert_close(model(x, mask), logits, rtol=0, atol=0)
        trace_logits = model.head(trace.spikes.mean(dim=0))
        params = tuple(model.parameters())
        full_grads = torch.autograd.grad(trace_logits.square().sum(), params)
        fast_grads = torch.autograd.grad(logits.square().sum(), params)
        for full, fast in zip(full_grads, fast_grads):
            torch.testing.assert_close(full, fast, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
