"""PA0-v2 synthetic acceptance & analytic/finite-difference gradient checks."""

from __future__ import annotations

import math
import unittest

import torch

from polarattn.attention import weight_rows as weight_rows_v1
from polarattn.attention_v2 import (
    PolarAttentionV2,
    UnitRMSQuantizer,
    qk_rmsnorm,
    score_scale_for,
    weight_rows_v2,
)
from polarattn.model import PAClassifier
from polarattn.model_v2 import PAClassifierV2


class TestAttentionV2(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_odd_symmetry_sign_preservation_and_zero_anchoring(self) -> None:
        torch.manual_seed(11)
        scores = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [2.5, -1.2, 0.0, 0.4, -3.0],
                [0.0, 1.5, 0.0, 3.0, 0.0],
                [-0.1, -2.0, 0.0, -0.5, 0.0],
            ],
            dtype=torch.float64,
        )
        legal = torch.tensor(
            [
                [True, True, True, True, False],
                [True, True, True, True, True],
                [True, True, True, True, False],
                [True, True, True, False, False],
            ]
        )
        for mapping in ("sinh_cosh", "bipolar_softmax", "sinh_cosh_pow2"):
            w_pos = weight_rows_v2(scores, legal, mapping)
            w_neg = weight_rows_v2(-scores, legal, mapping)
            self.assertTrue(
                torch.allclose(w_neg, -w_pos, atol=1e-14, rtol=1e-14),
                f"odd symmetry failed for {mapping}",
            )
            self.assertTrue((w_pos[0] == 0).all().item(), f"all-zero row must be exact zero for {mapping}")
            self.assertTrue((w_pos[~legal] == 0).all().item(), f"illegal entries must be exact zero for {mapping}")

        for mapping in ("sinh_cosh", "sinh_cosh_pow2"):
            w = weight_rows_v2(scores, legal, mapping)
            self.assertTrue((w[(scores > 0) & legal] > 0).all().item())
            self.assertTrue((w[(scores < 0) & legal] < 0).all().item())
            self.assertTrue((w[(scores == 0) & legal] == 0).all().item())
            # On non-negative row (row 2), weights must be strictly non-negative and zero-score keys exact 0
            self.assertTrue((w[2] >= 0).all().item())
            self.assertEqual(w[2, 0].item(), 0.0)
            self.assertEqual(w[2, 2].item(), 0.0)
            # Zero-score key abstention: adding more zero-score keys shrinks nonzero weights via cosh(0)=1
            s_short = torch.tensor([[1.5, 0.0]], dtype=torch.float64)
            s_long = torch.tensor([[1.5, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
            w_short = weight_rows_v2(s_short, torch.ones_like(s_short, dtype=torch.bool), mapping)
            w_long = weight_rows_v2(s_long, torch.ones_like(s_long, dtype=torch.bool), mapping)
            self.assertGreater(w_short[0, 0].item(), w_long[0, 0].item())
            self.assertEqual(w_long[0, 1:].abs().max().item(), 0.0)

        # bipolar_softmax exact zero-sum
        w_bp = weight_rows_v2(scores, legal, "bipolar_softmax")
        self.assertLess(w_bp.sum(dim=-1).abs().max().item(), 1e-14)

    def test_empty_rows_and_illegal_nan_inf_isolation(self) -> None:
        for mapping in ("sinh_cosh", "softmax", "bipolar_softmax", "sinh_cosh_pow2"):
            scores = torch.tensor(
                [
                    [float("nan"), float("inf"), float("-inf")],
                    [1.2, float("nan"), -0.7],
                    [0.0, 0.0, float("inf")],
                ],
                dtype=torch.float64,
                requires_grad=True,
            )
            legal = torch.tensor(
                [
                    [False, False, False],
                    [True, False, True],
                    [True, True, False],
                ]
            )
            w = weight_rows_v2(scores, legal, mapping)
            self.assertTrue(torch.isfinite(w).all().item(), f"non-finite weights for {mapping}")
            self.assertTrue((w[0] == 0).all().item(), f"empty row non-zero for {mapping}")
            self.assertTrue((w[~legal] == 0).all().item(), f"illegal entry non-zero for {mapping}")

            loss = (w * torch.tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 0.8], [0.3, -0.4, 2.0]], dtype=torch.float64)).sum()
            loss.backward()
            self.assertTrue(torch.isfinite(scores.grad).all().item(), f"non-finite grad for {mapping}")
            self.assertTrue((scores.grad[0] == 0).all().item(), f"empty row grad non-zero for {mapping}")
            self.assertTrue((scores.grad[~legal] == 0).all().item(), f"illegal grad non-zero for {mapping}")

    def test_bounded_l1_and_overflow_safety_across_lengths(self) -> None:
        for dtype in (torch.float32, torch.float64):
            for length in (1, 4, 16, 64, 256):
                g = torch.Generator().manual_seed(100 + length)
                raw = torch.randn((3, length), generator=g, dtype=dtype)
                # Row 0: moderate scores; Row 1: extreme |s| up to 50; Row 2: single +50 peak + -50 opponent
                raw[1] = raw[1].clamp(-1, 1) * 50.0
                raw[2] = 0.0
                raw[2, 0] = 50.0
                if length > 1:
                    raw[2, -1] = -50.0
                legal = torch.ones((3, length), dtype=torch.bool)

                for mapping in ("sinh_cosh", "softmax", "bipolar_softmax", "sinh_cosh_pow2"):
                    s = raw.clone().requires_grad_(True)
                    w = weight_rows_v2(s, legal, mapping)
                    self.assertTrue(torch.isfinite(w).all().item(), f"{mapping} non-finite at L={length}, {dtype}")
                    l1 = w.abs().sum(dim=-1)
                    if mapping in ("sinh_cosh", "sinh_cosh_pow2"):
                        # Strict L1 < 1 (in FP32 at s=50, exp(-100) underflows so tanh(50) rounds to 1.0 in float32;
                        # test strict < 1 on moderate scores and <= 1 + eps on |s|=50).
                        self.assertLess(l1[0].item(), 1.0)
                        self.assertLessEqual(l1.max().item(), 1.0 + 1e-6)
                    elif mapping == "bipolar_softmax":
                        self.assertLessEqual(l1.max().item(), 1.0 + 1e-6)
                    else:
                        self.assertTrue(torch.allclose(l1, torch.ones_like(l1), atol=1e-5))

                    # Backward finiteness even at |s|=50
                    (w * torch.randn_like(w)).sum().backward()
                    self.assertTrue(torch.isfinite(s.grad).all().item(), f"{mapping} grad non-finite at L={length}")

                # Exact L=1 identities
                if length == 1:
                    s1 = raw.clone()
                    w_sc = weight_rows_v2(s1, legal, "sinh_cosh")
                    self.assertTrue(torch.allclose(w_sc, torch.tanh(s1), atol=1e-6, rtol=1e-6))
                    w_bp = weight_rows_v2(s1, legal, "bipolar_softmax")
                    self.assertTrue((w_bp == 0).all().item())
                    w_sm = weight_rows_v2(s1, legal, "softmax")
                    self.assertTrue(torch.allclose(w_sm, torch.ones_like(s1), atol=1e-6))

    def test_sinh_cosh_exact_jacobian_and_gradcheck(self) -> None:
        torch.manual_seed(77)
        s = torch.randn((4, 7), dtype=torch.float64, requires_grad=True)
        legal = torch.tensor(
            [
                [True, True, True, True, True, True, True],
                [True, False, True, True, False, True, False],
                [True, False, False, False, False, False, False],
                [False, False, False, False, False, False, False],
            ]
        )
        # Finite-difference gradcheck (rel_err < 1e-5, actually < 1e-6)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda x: weight_rows_v2(x, legal, "sinh_cosh"),
                (s,),
                eps=1e-6,
                atol=1e-7,
                rtol=1e-6,
            )
        )

        # Analytic Jacobian check: dw_j / ds_k = p_abs_j * delta_jk - w_j * w_k
        for row_idx in (0, 1, 2):
            s_row = s[row_idx].detach().clone().requires_grad_(True)
            leg_row = legal[row_idx]
            w_row = weight_rows_v2(s_row, leg_row, "sinh_cosh")
            # Build exact autograd Jacobian [K, K]
            jac_auto = torch.zeros((7, 7), dtype=torch.float64)
            for j in range(7):
                if s_row.grad is not None:
                    s_row.grad.zero_()
                w_row[j].backward(retain_graph=True)
                jac_auto[j] = s_row.grad.detach()

            # Analytic formula
            safe = s_row.detach().masked_fill(~leg_row, 0)
            m = safe.abs().masked_fill(~leg_row, 0).amax()
            cosh_shifted = (torch.exp(safe - m) + torch.exp(-safe - m)).masked_fill(~leg_row, 0)
            p_abs = cosh_shifted / cosh_shifted.sum()
            w_det = w_row.detach()
            jac_exact = torch.diag(p_abs) - torch.outer(w_det, w_det)

            err = (jac_auto - jac_exact).abs().max().item()
            self.assertLess(err, 1e-12, f"analytic Jacobian mismatch on row {row_idx}: {err}")
            # Uniform L1 Jacobian bound < 2
            self.assertLess(jac_exact.abs().sum().item(), 2.0)

    def test_cancellation_self_damping_vs_v1_pow2_l1(self) -> None:
        # At all-zero / completely cancelled scores, sinh_cosh Jacobian is (1/L)*I,
        # so dL/ds decays smoothly as 1/L (L2 norm as 1/sqrt(L)), whereas v1 pow2_l1
        # clamps denom=1 so dL/dA = 1 regardless of L!
        v2_norms = []
        v1_norms = []
        lengths = (1, 4, 16, 64, 256)
        for L in lengths:
            legal = torch.ones((1, L), dtype=torch.bool)
            # Unit upstream gradient on every key
            g_out = torch.ones((1, L), dtype=torch.float64)

            s_v2 = torch.zeros((1, L), dtype=torch.float64, requires_grad=True)
            w_v2 = weight_rows_v2(s_v2, legal, "sinh_cosh")
            (w_v2 * g_out).sum().backward()
            # Every coordinate gradient should equal 1/L exactly
            expected = torch.full((1, L), 1.0 / L, dtype=torch.float64)
            self.assertTrue(torch.allclose(s_v2.grad, expected, atol=1e-14, rtol=1e-14))
            v2_norms.append(s_v2.grad.norm().item())

            s_v1 = torch.zeros((1, L), dtype=torch.float64, requires_grad=True)
            w_v1 = weight_rows_v1(s_v1, legal, "pow2_l1", head_width=32)
            (w_v1 * g_out).sum().backward()
            v1_norms.append(s_v1.grad.norm().item())

        # v2 norm strictly decreases with L (1/sqrt(L)), while v1 grows as sqrt(L)!
        for prev, curr in zip(v2_norms, v2_norms[1:], strict=False):
            self.assertGreater(prev, curr)
        self.assertAlmostEqual(v2_norms[0] / v2_norms[-1], math.sqrt(256.0), places=10)
        self.assertAlmostEqual(v1_norms[-1] / v1_norms[0], math.sqrt(256.0), places=10)

    def test_sinh_cosh_pow2_exact_forward_and_smooth_base2_backward(self) -> None:
        # Include exact power-of-2 denominator boundary cases:
        # L=1, s=0 -> denom_smooth = 2.0 (exact pow2)
        # L=2, s=[0,0] -> denom_smooth = 4.0 (exact pow2)
        # L=3, s=[0,0,0] -> denom_smooth = 6.0 -> pow2 = 8.0
        # L=4, s=[1, 0, -1, 0] -> m=1, pos+neg = [1.25, 1.0, 1.25, 1.0] -> sum=4.5 -> pow2=8.0
        scores = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, -1.0, 0.0],
                [2.5, -0.5, 1.2, -2.5],
                [0.3, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float64,
            requires_grad=True,
        )
        legal = torch.tensor(
            [
                [True, True, False, False],  # denom = 4.0 -> 4.0
                [True, True, True, True],    # denom = 4.5 -> 8.0
                [True, True, True, True],
                [True, False, False, False], # denom = 1 + 2^(-0.6) in (1, 2) -> 2.0
            ]
        )
        w_pow2 = weight_rows_v2(scores, legal, "sinh_cosh_pow2")

        # Independent reference forward
        with torch.no_grad():
            safe = scores.masked_fill(~legal, 0)
            m = safe.abs().masked_fill(~legal, 0).amax(dim=-1, keepdim=True)
            pos2 = torch.exp2(safe - m).masked_fill(~legal, 0)
            neg2 = torch.exp2(-safe - m).masked_fill(~legal, 0)
            denom = (pos2 + neg2).sum(dim=-1, keepdim=True)
            ceil_pow2 = torch.exp2(torch.ceil(torch.log2(denom)))
            ref_pow2 = (pos2 - neg2) / ceil_pow2
            self.assertTrue(torch.equal(w_pow2, ref_pow2), "sinh_cosh_pow2 forward must be bit-exact")

        # Backward must match smooth base-2 sinh_cosh (i.e. sinh_cosh(s * ln 2)) exactly
        g = torch.randn_like(w_pow2)
        (w_pow2 * g).sum().backward()
        grad_pow2 = scores.grad.detach().clone()

        scores_ref = scores.detach().clone().requires_grad_(True)
        w_smooth_ref = weight_rows_v2(scores_ref * math.log(2.0), legal, "sinh_cosh")
        (w_smooth_ref * g).sum().backward()
        grad_ref = scores_ref.grad.detach().clone()

        self.assertLess((grad_pow2 - grad_ref).abs().max().item(), 1e-13)

    def test_qk_rmsnorm_invariance_and_zero_safety(self) -> None:
        torch.manual_seed(5)
        u = torch.randn((2, 3, 4, 5, 16), dtype=torch.float64)
        mask = torch.tensor(
            [
                [True, True, True, False, False],
                [True, True, True, True, True],
                [True, False, False, False, False],
            ]
        )
        # Put an all-zero valid token at (b=1, l=2)
        u[:, 1, :, 2, :] = 0.0
        # Positive scale invariance on nonzero valid tokens (eps=1e-6 => exact for large scale)
        u1 = u.clone().requires_grad_(True)
        u2 = (u * 7.5).detach().clone().requires_grad_(True)
        out1 = qk_rmsnorm(u1, mask, eps=1e-6)
        out2 = qk_rmsnorm(u2, mask, eps=1e-6)

        # Unit RMS on non-zero valid tokens
        nonzero_valid = mask.clone()
        nonzero_valid[1, 2] = False
        rms1 = out1.square().mean(dim=-1).sqrt()
        selected_rms = rms1[:, :, :, :][nonzero_valid[None, :, None, :].expand_as(rms1)]
        self.assertTrue(torch.allclose(selected_rms, torch.ones_like(selected_rms), atol=1e-4))
        self.assertTrue(
            torch.allclose(
                out1.masked_select(nonzero_valid[None, :, None, :, None].expand_as(out1)),
                out2.masked_select(nonzero_valid[None, :, None, :, None].expand_as(out2)),
                atol=1e-4,
            )
        )
        # All-zero valid token stays 0 and has finite gradient 1/sqrt(eps)
        self.assertTrue((out1[:, 1, :, 2, :] == 0).all().item())
        # PAD tokens stay exact 0 with exact 0 gradient
        self.assertTrue((out1.masked_select(~mask[None, :, None, :, None].expand_as(out1)) == 0).all().item())
        out1.sum().backward()
        self.assertTrue(torch.isfinite(u1.grad).all().item())
        self.assertTrue(
            torch.allclose(u1.grad[:, 1, :, 2, :], torch.full_like(u1.grad[:, 1, :, 2, :], 1.0 / math.sqrt(1e-6)))
        )
        self.assertTrue((u1.grad.masked_select(~mask[None, :, None, :, None].expand_as(u1.grad)) == 0).all().item())

    def test_causal_prefix_invariance_and_parameter_parity(self) -> None:
        torch.manual_seed(99)
        for qk_mode, mapping in (
            ("signed", "sinh_cosh"),
            ("magnitude", "sinh_cosh"),
            ("binary", "sinh_cosh"),
            ("signed", "softmax"),
            ("signed", "bipolar_softmax"),
            ("signed", "sinh_cosh_pow2"),
            ("continuous", "softmax"),
        ):
            v2 = PAClassifierV2(128, qk_mode=qk_mode, mapping=mapping, steps=4, width=64, max_len=16, heads=4, ff_width=128)
            v1_mapping = "softmax" if qk_mode == "continuous" else "pow2_l1"
            v1 = PAClassifier(128, qk_mode=qk_mode, mapping=v1_mapping, steps=4, width=64, max_len=16, heads=4, ff_width=128)
            p_v2 = sum(p.numel() for p in v2.parameters() if p.requires_grad)
            p_v1 = sum(p.numel() for p in v1.parameters() if p.requires_grad)
            self.assertEqual(p_v2, p_v1, f"parameter count mismatch for {qk_mode}x{mapping}")

            ids = torch.randint(1, 128, (3, 12), dtype=torch.int64)
            mask = torch.ones((3, 12), dtype=torch.bool)
            mask[0, 9:] = False
            ids[0, 9:] = 0

            # Calibrate and verify Q/K window remains exact 0.5
            v2.calibrate(ids, mask, batch_size=2)
            if v2.block.attn.q_quantizer is not None:
                self.assertTrue((v2.block.attn.q_quantizer.window == 0.5).all().item())
                self.assertTrue((v2.block.attn.k_quantizer.window == 0.5).all().item())

            # Causal prefix invariance: modify tokens >= 6, verify prefix [:6] is bit-identical
            ids_mod = ids.clone()
            ids_mod[:, 6:] = torch.randint(1, 128, (3, 6), dtype=torch.int64)
            ids_mod[0, 9:] = 0
            f1 = v2.token_features(ids, mask, causal=True)
            f2 = v2.token_features(ids_mod, mask, causal=True)
            self.assertTrue(
                torch.equal(f1[:, :, :6, :], f2[:, :, :6, :]),
                f"causal prefix invariance broken for {qk_mode}x{mapping}",
            )

    def test_quantizer_tail_gradient_symmetry(self) -> None:
        # Verify B arm has strictly 0 negative-tail gradient, while S/M arms cover both tails symmetrically
        torch.manual_seed(123)
        mask = torch.ones((2, 16), dtype=torch.bool)
        for mode in ("binary", "magnitude", "signed"):
            q = UnitRMSQuantizer((2, 2), mode)
            # Construct preactivations placed symmetrically inside positive and negative windows around +-theta
            theta = q.theta.detach()[..., None, None]  # [T, H, 1, 1] -> broadcast to [T, B, H, L, C]
            theta_b = theta[:, None, :, :, :]
            u = torch.zeros((2, 2, 2, 16, 8), dtype=torch.float32)
            u[..., :8, :] = theta_b + 0.1  # inside positive window
            u[..., 8:, :] = -(theta_b + 0.1)  # inside negative window
            u.requires_grad_(True)
            codes, events, _ = q(u, mask)
            # Backprop only through task codes S
            (codes * torch.ones_like(codes)).sum().backward()
            pos_grad = u.grad[..., :8, :]
            neg_grad = u.grad[..., 8:, :]
            self.assertGreater(pos_grad.abs().mean().item(), 0.0)
            if mode == "binary":
                self.assertEqual(neg_grad.abs().max().item(), 0.0)
            elif mode == "magnitude":
                # Magnitude: negative branch has d(code)/du < 0 symmetrically opposite to pos branch
                self.assertTrue(torch.allclose(neg_grad, -pos_grad, atol=1e-6))
            else:
                # Signed: both positive jump (0->+1) and negative jump (-1->0) have d(code)/du > 0 symmetrically!
                self.assertTrue(torch.allclose(neg_grad, pos_grad, atol=1e-6))

    def test_score_scale_values(self) -> None:
        self.assertAlmostEqual(score_scale_for("signed", 32), 0.2 * math.sqrt(32.0), places=12)
        self.assertAlmostEqual(score_scale_for("magnitude", 32), 0.2 * math.sqrt(32.0), places=12)
        self.assertAlmostEqual(score_scale_for("binary", 32), 0.2 * math.sqrt(32.0), places=12)
        self.assertAlmostEqual(score_scale_for("continuous", 32), math.sqrt(32.0), places=12)


if __name__ == "__main__":
    unittest.main()
