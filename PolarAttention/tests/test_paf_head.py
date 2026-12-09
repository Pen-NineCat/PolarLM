import json
import math
import unittest
from dataclasses import asdict
from unittest.mock import patch

import torch

from polarattn.paf_head import (
    FEATURE_DIM,
    Head,
    ProbeConvergenceError,
    Scale,
    fit_pair,
    fit_recipe,
    predict,
)


DTYPE = torch.float64


def _fit_fixture():
    s = torch.full((8, FEATURE_DIM), 5.0, dtype=DTYPE)
    m = s.clone()
    s[:, 0] = torch.tensor([-5, -4, -3, -2, 2, 3, 4, 5])
    m[:, 0] = torch.tensor([17, 18, 17, 18, 17, 18, 17, 18])
    m[:, 1] = 5.00002
    s[:, 2] = 1.0
    m[:, 2] = 3.0
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    return s, m, labels


class TestPAFHead(unittest.TestCase):
    def test_shared_population_scale_and_two_arm_fit(self):
        s, m, y = _fit_fixture()
        result = fit_pair(s, m, y)
        recipe = fit_recipe()
        self.assertEqual(recipe["ridge"], 1e-3)
        self.assertEqual(recipe["std_floor"], 1e-4)
        self.assertEqual(recipe["feature_dim"], 512)
        self.assertLessEqual(recipe["max_iter"], 200)

        # Reference uses literal equal-weight concatenation, not the merge formula.
        joined = torch.cat([s, m])
        expected_mean = joined.mean(0)
        expected_std = (joined - expected_mean).square().mean(0).sqrt().clamp_min(1e-4)
        torch.testing.assert_close(result.scale.mean, expected_mean, atol=1e-14, rtol=0)
        torch.testing.assert_close(result.scale.std, expected_std, atol=1e-14, rtol=0)
        self.assertEqual(result.scale.std[1:4].tolist(), [1e-4, 1.0, 1e-4])

        receipt = json.loads(json.dumps(asdict(result.receipt), allow_nan=False))
        self.assertEqual((receipt["n_fit"], receipt["n_positive"]), (8, 4))
        for x, head, arm in ((s, result.s_head, "s"), (m, result.m_head, "m")):
            self.assertEqual(head.weight.shape, (512,))
            self.assertEqual(head.bias.shape, ())
            self.assertEqual(head.weight.dtype, DTYPE)
            self.assertEqual(head.bias.dtype, DTYPE)
            self.assertLessEqual(receipt[arm]["iterations"], receipt["max_iter"])
            self.assertGreater(receipt[arm]["evaluations"], 0)
            # Autograd + BCE reference audits the raw objective and gradient,
            # independently of the production gradient and preconditioner.
            w = head.weight.detach().clone().requires_grad_()
            b = head.bias.detach().clone().requires_grad_()
            z = ((x - expected_mean) / expected_std) @ w + b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y.to(DTYPE))
            loss = loss + 0.5e-3 * w.square().sum()
            dw, db = torch.autograd.grad(loss, (w, b))
            grad_l2 = (dw.square().sum() + db.square()).sqrt().item()
            self.assertAlmostEqual(receipt[arm]["objective"], loss.item(), places=14)
            self.assertAlmostEqual(receipt[arm]["grad_l2"], grad_l2, places=13)
            self.assertLessEqual(grad_l2, receipt["grad_l2_tol"])
            p = predict(x, result.scale, head)
            torch.testing.assert_close(p.margin, z.detach())
            torch.testing.assert_close(p.pred, (z.detach() > 0).long())
            self.assertEqual(p.margin.device.type, "cpu")
            self.assertEqual(p.margin.dtype, DTYPE)
        self.assertEqual(predict(s, result.scale, result.s_head).pred.tolist(), y.tolist())
        self.assertLess(result.receipt.s.objective, result.receipt.m.objective)

    def test_imbalanced_class_presence_no_reweighting_and_no_bias_penalty(self):
        s = torch.zeros((4, FEATURE_DIM), dtype=torch.float32)
        labels = torch.tensor([0, 1, 1, 1], dtype=torch.bool)
        result = fit_pair(s, s, labels)
        for head in (result.s_head, result.m_head):
            self.assertEqual(head.weight.count_nonzero().item(), 0)
            self.assertAlmostEqual(head.bias.item(), math.log(3), places=7)
        self.assertEqual(result.receipt.n_positive, 3)
        self.assertTrue((result.scale.std == 1e-4).all().item())

    def test_deterministic_repeated_and_swapped_arms_without_mutation(self):
        s, m, y = _fit_fixture()
        originals = [v.clone() for v in (s, m, y)]
        first = fit_pair(s, m, y)
        second = fit_pair(s, m, y)
        swapped = fit_pair(m, s, y)
        self.assertEqual(first.receipt, second.receipt)
        self.assertEqual(first.receipt.s, swapped.receipt.m)
        self.assertEqual(first.receipt.m, swapped.receipt.s)
        for result in (second, swapped):
            self.assertTrue(torch.equal(first.scale.mean, result.scale.mean))
            self.assertTrue(torch.equal(first.scale.std, result.scale.std))
        for a, b in (
            (first.s_head, second.s_head), (first.m_head, second.m_head),
            (first.s_head, swapped.m_head), (first.m_head, swapped.s_head),
        ):
            self.assertTrue(torch.equal(a.weight, b.weight))
            self.assertTrue(torch.equal(a.bias, b.bias))
        predict(torch.full_like(s, 1e10), first.scale, first.s_head)
        for original, actual in zip(originals, (s, m, y)):
            self.assertTrue(torch.equal(original, actual))
        self.assertTrue(torch.equal(first.scale.mean, second.scale.mean))
        self.assertTrue(torch.equal(first.s_head.weight, second.s_head.weight))

    def test_correlated_features_pass_strict_raw_gradient_gate(self):
        rng = torch.Generator().manual_seed(170)
        latent = torch.randn(256, 8, generator=rng, dtype=DTYPE)
        mix = torch.randn(8, FEATURE_DIM, generator=rng, dtype=DTYPE)
        noise = torch.randn(256, FEATURE_DIM, generator=rng, dtype=DTYPE)
        s = latent @ mix + 0.03 * noise
        m = latent @ mix.roll(1, 0) + 0.03 * noise
        y = (latent[:, 0] + 0.3 * noise[:, 0] > 0).long()
        result = fit_pair(s, m, y)
        self.assertLessEqual(result.receipt.s.grad_l2, result.receipt.grad_l2_tol)
        self.assertLessEqual(result.receipt.m.grad_l2, result.receipt.grad_l2_tol)

    def test_polish_recovers_from_near_stationary_lbfgs_roundoff(self):
        x = torch.zeros((4, FEATURE_DIM), dtype=DTYPE)
        labels = torch.tensor([0, 1, 1, 1])
        # With x=0, the change of coordinates gives b=2*u[-1]. Force a
        # realistic near-stationary L-BFGS exit independently of BLAS roundoff.
        def fake_lbfgs_exit(solver, closure):
            u = solver.param_groups[0]["params"][0]
            u[-1] = (math.log(3) + 1e-6) / 2
            solver.state[u].update(n_iter=1, func_evals=1)
            closure()

        with patch.object(torch.optim.LBFGS, "step", fake_lbfgs_exit):
            result = fit_pair(x, x, labels)
        self.assertEqual(fit_recipe()["polish_max_steps"], 1)
        for head, receipt in ((result.s_head, result.receipt.s), (result.m_head, result.receipt.m)):
            self.assertEqual(receipt.polish_steps, 1)
            self.assertLess(receipt.grad_l2, 1e-12)
            self.assertAlmostEqual(head.bias.item(), math.log(3), places=11)

    def test_gate_rejects_pair_at_short_cap(self):
        s, m, y = _fit_fixture()
        with self.assertRaises(ProbeConvergenceError) as ctx:
            fit_pair(s, m, y, max_iter=1)
        receipt = ctx.exception.receipt
        self.assertEqual(receipt.max_iter, 1)
        self.assertLessEqual(receipt.s.iterations, 1)
        self.assertLessEqual(receipt.m.iterations, 1)
        self.assertGreater(max(receipt.s.grad_l2, receipt.m.grad_l2), receipt.grad_l2_tol)

    def test_stop_hook_can_abort_inside_solver(self):
        s, m, y = _fit_fixture()
        calls = 0

        def check_stop():
            nonlocal calls
            calls += 1
            if calls == 3:  # Setup, S preconditioner, then the first closure.
                raise RuntimeError("stop requested")

        with self.assertRaisesRegex(RuntimeError, "stop requested"):
            fit_pair(s, m, y, check_stop=check_stop)

    def test_unrounded_margin_and_strict_positive_rule(self):
        x = torch.zeros((5, FEATURE_DIM), dtype=DTYPE)
        x[:, 0] = torch.tensor([-1e300, -1e-100, 0, 1e-100, 1e300], dtype=DTYPE)
        scale = Scale(torch.zeros_like(x[0]), torch.ones_like(x[0]))
        w = torch.zeros_like(x[0])
        w[0] = 1.0
        head = Head(w, x.new_zeros(()))
        p = predict(x, scale, head)
        self.assertTrue(torch.equal(p.margin, x[:, 0]))
        self.assertEqual(p.pred.tolist(), [0, 0, 0, 1, 1])
        w[0] = 1e10
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            predict(x, scale, head)

    def test_rejects_bad_shapes_classes_and_nonfinite_data(self):
        s, m, y = _fit_fixture()
        for left, right, labels in (
            (s[:-1], m, y), (s[:, :-1], m[:, :-1], y), (s.long(), m, y),
            (s, m, y[:, None]), (s, m, torch.zeros_like(y)), (s, m, y + 1),
            (s[:0], m[:0], y[:0]), (s, m, y.float().fill_(float("nan"))),
        ):
            with self.subTest(shapes=(left.shape, right.shape, labels.shape)), self.assertRaises(ValueError):
                fit_pair(left, right, labels)
        for value in (float("inf"), float("nan")):
            bad = m.clone()
            bad[0, 0] = value
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                fit_pair(s, bad, y)
        for cap in (0, 201, True, 2.5):
            with self.subTest(cap=cap), self.assertRaisesRegex(ValueError, "max_iter"):
                fit_pair(s, m, y, max_iter=cap)


if __name__ == "__main__":
    unittest.main()
