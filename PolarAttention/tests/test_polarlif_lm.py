"""Unit tests for minimal causal sequence-axis PolarLIF integration into Route 1 AllSpikeLM."""

from __future__ import annotations

import hashlib
import math
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from polarattn.allspike_lm import AllSpikeLM
from polarattn.e1_lm import ByteLMSplit
from polarattn.polarlif_lm import (
    PolarLIFLM,
    SeqPTCLIFSite,
    _SignedEvent,
    calibrate_magnitude_from_event_model,
    make_optimizer,
)

_FROZEN_NEURON_SHA256 = "a5994b530de3c65b66a4ac2a5f6f69feea1c9f54c15e348bab3f9987b7b8fcb9"


class TestPolarLIFLM(unittest.TestCase):
    def test_frozen_polarlif_neuron_file_is_untouched(self) -> None:
        neuron_path = Path(__file__).resolve().parents[2] / "PolarLIF" / "ptc_lif" / "neuron.py"
        actual = hashlib.sha256(neuron_path.read_bytes()).hexdigest()
        self.assertEqual(actual, _FROZEN_NEURON_SHA256)

    def test_signed_event_forward_and_triangular_backward(self) -> None:
        u = torch.tensor(
            [-1.5, -1.25, -1.0, -0.75, -0.5, 0.0, 0.5, 0.75, 1.0, 1.25, 1.5],
            dtype=torch.float64,
            requires_grad=True,
        )
        ev = _SignedEvent.apply(u)
        expected_ev = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.float64)
        expected_grad = torch.tensor([0.0, -1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0, 0.0], dtype=torch.float64)
        torch.testing.assert_close(ev, expected_ev, rtol=0, atol=0)
        (grad,) = torch.autograd.grad(ev.sum(), u)
        torch.testing.assert_close(grad, expected_grad, rtol=0, atol=0)

    def test_tied_decay_parameters_recover_baselines_step_by_step(self) -> None:
        torch.manual_seed(7)
        u = torch.randn(1, 3, 16, 8, dtype=torch.float64)
        mask = torch.ones(3, 16, dtype=torch.bool)
        mask[1, 12:] = False

        shared = SeqPTCLIFSite(8, 1, "shared").double()
        event = SeqPTCLIFSite(8, 1, "event").double()
        polarity = SeqPTCLIFSite(8, 1, "polarity").double()

        with torch.no_grad():
            a_val = torch.tensor([0.4, 1.2, -0.5, 0.0, 0.8, -0.2, 1.5, 0.3], dtype=torch.float64)
            f_val = torch.tensor([-0.6, 0.3, 0.7, -0.4, 0.2, -0.8, 0.1, 0.5], dtype=torch.float64)
            for mod in (shared, event, polarity):
                mod.neuron.a.copy_(a_val)

            s_sh, ev_sh, _ = shared(u, mask)
            s_ev0, ev_ev0, _ = event(u, mask)
            s_po0, ev_po0, _ = polarity(u, mask)
            torch.testing.assert_close(s_ev0, s_sh, rtol=0, atol=0)
            torch.testing.assert_close(s_po0, s_sh, rtol=0, atol=0)
            torch.testing.assert_close(ev_po0, ev_sh, rtol=0, atol=0)

            # Tie only d = 0 -> polarity recovers event exactly
            event.neuron.f.copy_(f_val)
            polarity.neuron.f.copy_(f_val)
            s_ev, ev_ev, _ = event(u, mask)
            s_po, ev_po, _ = polarity(u, mask)
            self.assertFalse(torch.equal(s_ev, s_sh))
            torch.testing.assert_close(s_po, s_ev, rtol=0, atol=0)
            torch.testing.assert_close(ev_po, ev_ev, rtol=0, atol=0)

    def test_valid_mask_zeros_pad_outputs_and_gradients(self) -> None:
        torch.manual_seed(11)
        site = SeqPTCLIFSite(6, 1, "polarity", init_theta=0.5).double()
        u = torch.randn(1, 2, 10, 6, dtype=torch.float64, requires_grad=True)
        mask = torch.ones(2, 10, dtype=torch.bool)
        mask[0, 6:] = False
        mask[1, 4:] = False

        spikes, events, _ = site(u, mask)
        self.assertTrue((spikes[:, 0, 6:, :] == 0).all())
        self.assertTrue((spikes[:, 1, 4:, :] == 0).all())
        self.assertTrue((events[:, 0, 6:, :] == 0).all())
        self.assertTrue((events[:, 1, 4:, :] == 0).all())

        (grad_u,) = torch.autograd.grad((spikes.sum() + events.sum()), u)
        self.assertTrue((grad_u[:, 0, 6:, :] == 0).all())
        self.assertTrue((grad_u[:, 1, 4:, :] == 0).all())

    def test_seq_axis_ptclif_trains_a_f_d_with_nonzero_gradients(self) -> None:
        torch.manual_seed(19)
        site = SeqPTCLIFSite(8, 1, "polarity", init_theta=1.0).double()
        with torch.no_grad():
            site.neuron.f.fill_(0.2)
            site.neuron.d.fill_(0.3)
        u = torch.randn(1, 4, 24, 8, dtype=torch.float64, requires_grad=True)
        mask = torch.ones(4, 24, dtype=torch.bool)
        spikes, _, diag = site(u, mask, diagnostics=True)
        assert diag is not None
        self.assertGreater(diag["pos_events"], 0)
        self.assertGreater(diag["neg_events"], 0)
        self.assertGreater(diag["res_abs_sum"], 0.0)

        w = torch.randn_like(spikes)
        loss = (spikes * w).sum()
        g_a, g_f, g_d, g_rho = torch.autograd.grad(
            loss, (site.neuron.a, site.neuron.f, site.neuron.d, site.rho)
        )
        self.assertGreater(g_a.abs().max().item(), 0.0)
        self.assertGreater(g_f.abs().max().item(), 0.0)
        self.assertGreater(g_d.abs().max().item(), 0.0)
        self.assertGreater(g_rho.abs().max().item(), 0.0)

    def test_calibrate_theta_hits_target_rate_and_matches_across_variants(self) -> None:
        torch.manual_seed(23)
        u = torch.randn(1, 32, 32, 16)
        mask = torch.ones(32, 32, dtype=torch.bool)
        thetas = []
        for variant in ("shared", "event", "polarity"):
            site = SeqPTCLIFSite(16, 1, variant)
            th = site.calibrate_theta([(u, mask)], target_rate=0.20)
            thetas.append(th)
            with torch.no_grad():
                spikes, _, _ = site(u, mask)
                rate = (spikes != 0).float().mean().item()
            self.assertAlmostEqual(rate, 0.20, delta=0.015)
        self.assertAlmostEqual(thetas[0], thetas[1], places=6)
        self.assertAlmostEqual(thetas[0], thetas[2], places=6)

    def test_causal_prefix_invariance_and_paired_init_with_r1_s_qk(self) -> None:
        torch.manual_seed(0)
        ref = AllSpikeLM(
            continuous_ref=False,
            embed_mode="signed",
            in_mode="signed",
            qk_mode="binary",
            v_mode="signed",
            ffn_mode="signed",
            deep_mode="signed",
            mapping="exp2_intshift",
            n_layers=2,
            steps=1,
            width=32,
            heads=4,
            ff_width=64,
        )
        stateless = PolarLIFLM(lif_site="none", seed=0, n_layers=2, steps=1, width=32, heads=4, ff_width=64)
        lif_d = PolarLIFLM(lif_site="D", lif_variant="polarity", seed=0, n_layers=2, steps=1, width=32, heads=4, ff_width=64)
        lif_e = PolarLIFLM(lif_site="E", lif_variant="polarity", seed=0, n_layers=2, steps=1, width=32, heads=4, ff_width=64)

        # Shared initial weights across all arms
        for name, p in ref.named_parameters():
            if name in dict(lif_d.backbone.named_parameters()):
                torch.testing.assert_close(dict(lif_d.backbone.named_parameters())[name], p, rtol=0, atol=0)
        self.assertEqual(
            sum(p.numel() for p in lif_d.parameters()) - sum(p.numel() for p in stateless.parameters()),
            3 * 32,
        )

        ids = torch.randint(3, 128, (2, 20))
        mask = torch.ones(2, 20, dtype=torch.bool)
        with torch.no_grad():
            ref_logits, _ = ref(ids, mask)
            st_logits, _ = stateless(ids, mask)
            torch.testing.assert_close(st_logits, ref_logits, rtol=0, atol=0)

            for model in (lif_d, lif_e):
                full_logits, _ = model(ids, mask)
                pref_logits, _ = model(ids[:, :11], mask[:, :11])
                torch.testing.assert_close(pref_logits, full_logits[:, :11], rtol=0, atol=0)

    def test_optimizer_groups_and_b3_magnitude_calibration(self) -> None:
        torch.manual_seed(31)
        ids = torch.randint(3, 128, (8, 24))
        tgt = torch.randint(3, 128, (8, 24))
        vm = torch.ones(8, 24, dtype=torch.bool)
        tm = torch.ones(8, 24, dtype=torch.bool)
        split = ByteLMSplit(
            name="synth",
            inputs=ids,
            targets=tgt,
            valid_mask=vm,
            target_mask=tm,
            work_names=("w0",),
            work_window_counts={"w0": 8},
        )

        ev_model = PolarLIFLM(lif_site="D", lif_variant="event", seed=0, n_layers=1, steps=1, width=16, heads=2, ff_width=32)
        ev_model.calibrate(split, max_windows=8, batch_size=8)

        opt = make_optimizer(ev_model, lr=3e-3, weight_decay=0.01)
        self.assertEqual(len(opt.param_groups), 2)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.01)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        self.assertEqual(sum(p.numel() for p in opt.param_groups[1]["params"]), 2 * 16 + 1)

        m, h = calibrate_magnitude_from_event_model(
            ev_model, split, torch.device("cpu"), max_windows=8, batch_size=8, min_channel_events=4
        )
        self.assertEqual(m.shape, (16,))
        self.assertEqual(h.shape, (16,))
        self.assertTrue(torch.isfinite(m).all() and (m >= 0).all())
        self.assertTrue(torch.isfinite(h).all() and (h >= 0.25).all())

        mag_model = PolarLIFLM(
            lif_site="D",
            lif_variant="magnitude_calibrated",
            gate_calibration=(m, h),
            seed=0,
            n_layers=1,
            steps=1,
            width=16,
            heads=2,
            ff_width=32,
        )
        logits, rl = mag_model(ids, vm)
        loss = F.cross_entropy(logits.reshape(-1, mag_model.vocab_size), tgt.reshape(-1)) + 0.5 * rl
        loss.backward()
        assert mag_model.lif_module is not None
        self.assertIsNotNone(mag_model.lif_module.neuron.d.grad)
        self.assertTrue(torch.isfinite(mag_model.lif_module.neuron.d.grad).all())

    def test_t4_slot_t_and_seq_l_calibration_gradients_and_core5_parity(self) -> None:
        from polarattn.polarlif_lm import get_lif_arm_configs

        torch.manual_seed(41)
        u = torch.randn(4, 16, 20, 12)
        mask = torch.ones(16, 20, dtype=torch.bool)
        mask[0, 14:] = False

        # 1. Both seq_L and slot_T calibrate every single slot t=0..3 to 0.20 +- 0.02
        for axis in ("seq_L", "slot_T"):
            site = SeqPTCLIFSite(12, 4, "polarity", axis=axis)
            site.calibrate_theta([(u, mask)], target_rate=0.20)
            with torch.no_grad():
                spikes, _, diag = site(u, mask, diagnostics=True)
            assert diag is not None
            slot_rates = [e / d for e, d in zip(diag["slot_events"], diag["slot_denom"])]
            for r in slot_rates:
                self.assertAlmostEqual(r, 0.20, delta=0.02)
            # PAD positions strictly zero
            self.assertTrue((spikes[:, 0, 14:, :] == 0).all())

        # 2. slot_T at T=4 trains a, f, d with non-zero gradients and no cross-token leakage
        site_t = SeqPTCLIFSite(8, 4, "polarity", axis="slot_T", init_theta=1.0).double()
        with torch.no_grad():
            site_t.neuron.f.fill_(0.2)
            site_t.neuron.d.fill_(0.3)
        u_t = torch.randn(4, 2, 10, 8, dtype=torch.float64, requires_grad=True)
        m_t = torch.ones(2, 10, dtype=torch.bool)
        sp_t, _, diag_t = site_t(u_t, m_t, diagnostics=True)
        assert diag_t is not None
        self.assertGreater(diag_t["res_abs_sum"], 0.0)
        g_a, g_f, g_d, g_u = torch.autograd.grad(
            (sp_t * torch.randn_like(sp_t)).sum(),
            (site_t.neuron.a, site_t.neuron.f, site_t.neuron.d, u_t),
            retain_graph=True,
        )
        self.assertGreater(g_a.abs().max().item(), 0.0)
        self.assertGreater(g_f.abs().max().item(), 0.0)
        self.assertGreater(g_d.abs().max().item(), 0.0)
        # Token 3 loss must have zero grad on all other tokens in slot_T
        (g_tok3,) = torch.autograd.grad(sp_t[:, :, 3, :].sum(), u_t)
        self.assertEqual(g_tok3[:, :, :3, :].abs().max().item(), 0.0)
        self.assertEqual(g_tok3[:, :, 4:, :].abs().max().item(), 0.0)

        # 3. t4_core5 arm configs build cleanly with exact expected parameter counts & prefix invariance
        arms = get_lif_arm_configs("t4_core5")
        self.assertEqual(len(arms), 5)
        ids = torch.randint(3, 128, (2, 16))
        vm = torch.ones(2, 16, dtype=torch.bool)
        base_params = None
        for cfg in arms:
            model = PolarLIFLM(
                lif_site=cfg["lif_site"],
                lif_variant=cfg["lif_variant"],
                lif_axis=cfg.get("lif_axis", "seq_L"),
                embed_mode=cfg.get("embed_mode", "signed"),
                in_mode=cfg.get("in_mode", "signed"),
                qk_mode=cfg.get("qk_mode", "binary"),
                v_mode=cfg.get("v_mode", "signed"),
                ffn_mode=cfg.get("ffn_mode", "signed"),
                deep_mode=cfg.get("deep_mode", "signed"),
                seed=0,
                n_layers=2,
                steps=4,
                width=32,
                heads=4,
                ff_width=64,
            )
            n_p = sum(p.numel() for p in model.parameters())
            if cfg["lif_site"] == "none":
                if base_params is None:
                    base_params = n_p
                else:
                    self.assertEqual(n_p, base_params)
            elif cfg["lif_variant"] == "shared":
                assert base_params is not None
                self.assertEqual(n_p - base_params, 32)
            elif cfg["lif_variant"] == "polarity":
                assert base_params is not None
                self.assertEqual(n_p - base_params, 3 * 32)
            with torch.no_grad():
                full_l, _ = model(ids, vm)
                pref_l, _ = model(ids[:, :9], vm[:, :9])
                torch.testing.assert_close(pref_l, full_l[:, :9], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
