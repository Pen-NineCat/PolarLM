"""Unit tests for standalone PolarLIF v2 LM integration (E, D, ED sites)."""

from __future__ import annotations

import unittest

import torch
from torch.nn import functional as F

from polarattn.e1_lm import ByteLMSplit
from polarattn.polarlif_v2_lm import (
    PolarLIFV2LM,
    PolarLIFV2Site,
    evaluate_mid_replay_v2,
    evaluate_v2,
    get_v2_arm_configs,
    make_v2_optimizer,
)


class TestPolarLIFV2LM(unittest.TestCase):
    def test_v2_site_tying_calibration_and_unbiased_gradients(self) -> None:
        torch.manual_seed(17)
        u = torch.randn(1, 16, 24, 12)
        mask = torch.ones(16, 24, dtype=torch.bool)
        mask[0, 15:] = False

        thetas = []
        for variant in ("shared", "magnitude_pwl", "polarity"):
            site = PolarLIFV2Site(12, 1, variant)
            th = site.calibrate_theta([(u, mask)], target_rate=0.20)
            thetas.append(th)
            with torch.no_grad():
                sp, ev, diag = site(u, mask, diagnostics=True)
            assert diag is not None
            self.assertAlmostEqual(diag["events"] / diag["denom"], 0.20, delta=0.02)
            self.assertTrue((sp[:, 0, 15:, :] == 0).all())
            self.assertTrue((ev[:, 0, 15:, :] == 0).all())
        # All 3 variants initialize identically -> identical calibrated theta
        self.assertAlmostEqual(thetas[0], thetas[1], places=6)
        self.assertAlmostEqual(thetas[0], thetas[2], places=6)

        # Verify non-zero finite gradients on a, d, rho for both polarity and magnitude_pwl
        for variant in ("magnitude_pwl", "polarity"):
            site = PolarLIFV2Site(8, 1, variant, init_theta=1.2).double()
            u_g = torch.randn(1, 3, 16, 8, dtype=torch.float64, requires_grad=True)
            m_g = torch.ones(3, 16, dtype=torch.bool)
            sp, ev, _ = site(u_g, m_g)
            loss = (sp * torch.randn_like(sp)).sum() + 0.5 * ev.mean()
            ga, gd, gr = torch.autograd.grad(loss, (site.neuron.a, site.neuron.d, site.rho))
            self.assertGreater(ga.abs().max().item(), 0.0)
            self.assertGreater(gd.abs().max().item(), 0.0)
            self.assertGreater(gr.abs().max().item(), 0.0)

    def test_v2_lm_param_counts_paired_init_and_causal_prefix_invariance(self) -> None:
        ids = torch.randint(3, 128, (2, 20))
        vm = torch.ones(2, 20, dtype=torch.bool)

        for arm_set, n_sites in (("v2_d_core", 1), ("v2_e_core", 1), ("v2_ed_core", 2), ("v2_res_core", 3)):
            arms = get_v2_arm_configs(arm_set)
            base_params = None
            for cfg in arms:
                model = PolarLIFV2LM(
                    lif_site=cfg["lif_site"],
                    lif_variant=cfg["lif_variant"],
                    seed=0,
                    n_layers=2,
                    steps=1,
                    width=32,
                    heads=4,
                    ff_width=64,
                )
                n_p = sum(p.numel() for p in model.parameters())
                if cfg["lif_site"] == "none":
                    base_params = n_p
                elif cfg["lif_variant"] == "shared":
                    assert base_params is not None
                    self.assertEqual(n_p - base_params, n_sites * 32)
                else:
                    assert base_params is not None
                    self.assertEqual(n_p - base_params, n_sites * 2 * 32)

                with torch.no_grad():
                    full_l, _ = model(ids, vm)
                    pref_l, _ = model(ids[:, :11], vm[:, :11])
                    torch.testing.assert_close(pref_l, full_l[:, :11], rtol=0, atol=0)

        # Optimizer groups: weight_decay=0.0 on lif_e/lif_blocks/lif_d, 0.01 on backbone
        res_pol = PolarLIFV2LM(lif_site="RES", lif_variant="polarity", seed=0, n_layers=2, steps=1, width=16, heads=2, ff_width=32)
        opt = make_v2_optimizer(res_pol, lr=2e-3, weight_decay=0.01)
        self.assertEqual(len(opt.param_groups), 2)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.01)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        # 3 sites (E, B1_in, D) * (2*16 neuron params + 1 rho) = 99
        self.assertEqual(sum(p.numel() for p in opt.param_groups[1]["params"]), 3 * (2 * 16 + 1))

        logits, rl, details = res_pol(ids, vm, details=True)
        self.assertEqual(set(details["lif_sites"].keys()), {"E", "B1_in", "D"})
        loss = F.cross_entropy(logits.reshape(-1, res_pol.vocab_size), torch.randint(0, res_pol.vocab_size, (2 * 20,))) + 0.5 * rl
        loss.backward()
        for _, site in res_pol.iter_lif_sites():
            assert site.neuron.d is not None
            self.assertIsNotNone(site.neuron.d.grad)
            self.assertGreater(site.neuron.d.grad.abs().max().item(), 0.0)

    def test_per_channel_knee_calibration_and_mid_replay_restores_weights(self) -> None:
        torch.manual_seed(23)
        ids = torch.randint(3, 128, (8, 32))
        targets = torch.randint(3, 128, (8, 32))
        vm = torch.ones(8, 32, dtype=torch.bool)
        tm = torch.ones(8, 32, dtype=torch.bool)
        split = ByteLMSplit(
            name="synth",
            inputs=ids,
            targets=targets,
            valid_mask=vm,
            target_mask=tm,
            work_names=("w0",),
            work_window_counts={"w0": 8},
        )

        # 1. Per-channel median knee_m calibration hits ~50% outer carry exposure
        mag_lm = PolarLIFV2LM(lif_site="RES", lif_variant="magnitude_pwl", seed=0, n_layers=2, steps=1, width=16, heads=2, ff_width=32)
        mag_lm.calibrate(split, max_windows=8, batch_size=4)
        ev_mag = evaluate_v2(mag_lm, split, torch.device("cpu"), max_windows=8, collect_details=True)
        for sname, site in mag_lm.iter_lif_sites():
            assert site.neuron.knee_m is not None
            self.assertEqual(tuple(site.neuron.knee_m.shape), (16,))
            outer_frac = ev_mag["lif_sites"][sname]["carry_outer_frac"]
            self.assertAlmostEqual(outer_frac, 0.50, delta=0.05)

        # 2. Mean-preserving mid replay: zero delta at d=0, non-zero at d!=0, exact parameter restore
        pol_lm = PolarLIFV2LM(lif_site="RES", lif_variant="polarity", seed=0, n_layers=2, steps=1, width=16, heads=2, ff_width=32)
        pol_lm.calibrate(split, max_windows=8, batch_size=4)
        ev0 = evaluate_v2(pol_lm, split, torch.device("cpu"), max_windows=8, collect_details=False)
        rp0 = evaluate_mid_replay_v2(pol_lm, split, torch.device("cpu"), on_metrics=ev0, max_windows=8)
        assert rp0 is not None
        self.assertAlmostEqual(rp0["delta_nll_mid_minus_on"], 0.0, places=6)

        with torch.no_grad():
            for _, site in pol_lm.iter_lif_sites():
                assert site.neuron.d is not None
                site.neuron.d.normal_(mean=0.0, std=0.8)
        a_before = [site.neuron.a.detach().clone() for _, site in pol_lm.iter_lif_sites()]
        d_before = [site.neuron.d.detach().clone() for _, site in pol_lm.iter_lif_sites()]
        ev1 = evaluate_v2(pol_lm, split, torch.device("cpu"), max_windows=8, collect_details=False)
        rp1 = evaluate_mid_replay_v2(pol_lm, split, torch.device("cpu"), on_metrics=ev1, max_windows=8)
        assert rp1 is not None
        self.assertGreater(abs(rp1["delta_nll_mid_minus_on"]), 1e-6)
        for (_, site), a0, d0 in zip(pol_lm.iter_lif_sites(), a_before, d_before):
            torch.testing.assert_close(site.neuron.a, a0, rtol=0, atol=0)
            torch.testing.assert_close(site.neuron.d, d0, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
