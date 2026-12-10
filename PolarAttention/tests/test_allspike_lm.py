"""Unit tests for Route 1 All-Spiking, Softmax-Free, GELU-Free Causal LM."""

from __future__ import annotations

import unittest

import torch
from torch.nn import functional as F

from polarattn.allspike_lm import (
    AllSpikeCausalBlock,
    AllSpikeLM,
    analyze_route1_full,
    build_allspike_model,
    route1_full_arm_configs,
    route1_probe_arm_configs,
    smoke_arm_configs,
)
from polarattn.e1_lm import BOS_ID, BYTE_OFFSET, VOCAB_SIZE


class AllSpikeLMTests(unittest.TestCase):
    def _sample_batch(self, batch: int = 2, length: int = 16):
        torch.manual_seed(11)
        inp = torch.randint(BYTE_OFFSET, VOCAB_SIZE, (batch, length), dtype=torch.int64)
        inp[:, 0] = BOS_ID
        mask = torch.ones((batch, length), dtype=torch.bool)
        mask[1, -3:] = False
        return inp, mask

    def test_strict_all_spike_inputs_and_zero_gelu_contract(self) -> None:
        """Every Linear MatMul (qkv, fc1, fc2, lm_head) and Q/K/V must receive exact hard codes."""
        inp, mask = self._sample_batch()
        for mode, allowed in (
            ("binary", {0.0, 1.0}),
            ("magnitude", {0.0, 1.0}),
            ("signed", {-1.0, 0.0, 1.0}),
        ):
            cfg = dict(
                embed_mode=mode,
                in_mode=mode,
                qk_mode=mode,
                v_mode=mode,
                ffn_mode=mode,
                deep_mode=mode,
            )
            model = build_allspike_model(cfg, seed=0, n_layers=2, steps=1)
            model.eval()
            seen_linear_inputs: dict[str, torch.Tensor] = {}

            hooks = []
            for idx, blk in enumerate(model.blocks):
                assert isinstance(blk, AllSpikeCausalBlock)
                for sub_name, mod in (
                    (f"b{idx}.qkv", blk.attn.qkv),
                    (f"b{idx}.fc1", blk.fc1),
                    (f"b{idx}.fc2", blk.fc2),
                ):
                    hooks.append(
                        mod.register_forward_hook(
                            lambda m, args, out, k=sub_name: seen_linear_inputs.__setitem__(k, args[0].detach())
                        )
                    )
            assert model.embed_out is not None
            hooks.append(
                model.embed_out.register_forward_hook(
                    lambda m, args, out: seen_linear_inputs.__setitem__("embed_out", args[0].detach())
                )
            )
            hooks.append(
                model.lm_head.register_forward_hook(
                    lambda m, args, out: seen_linear_inputs.__setitem__("lm_head", args[0].detach())
                )
            )
            try:
                with torch.no_grad():
                    logits, rl, stats = model(inp, mask, details=True)
            finally:
                for h in hooks:
                    h.remove()

            self.assertTrue(torch.isfinite(logits).all().item())
            self.assertTrue(torch.isfinite(rl).item())
            self.assertEqual(
                set(seen_linear_inputs.keys()),
                {"embed_out", "b0.qkv", "b0.fc1", "b0.fc2", "b1.qkv", "b1.fc1", "b1.fc2", "lm_head"},
            )
            for name, x in seen_linear_inputs.items():
                vals = set(x.unique().tolist())
                self.assertTrue(vals.issubset(allowed), f"{mode}/{name} had non-spike inputs: {vals}")
                # Verify actually emits spikes (not dead all-zero)
                self.assertIn(1.0, vals, f"{mode}/{name} emitted zero positive spikes")
                if mode == "signed":
                    self.assertIn(-1.0, vals, f"{mode}/{name} emitted zero negative spikes")

            # Also check Q, K, V codes from attention diagnostics
            for b_idx, bst in enumerate(stats["blocks"]):
                for site in ("q", "k", "v"):
                    self.assertGreater(bst[site]["events"], 0.0, f"{mode}/b{b_idx}/{site} dead")
                    if mode == "signed":
                        self.assertGreater(bst[site]["neg"], 0.0, f"{mode}/b{b_idx}/{site} zero neg")
                    else:
                        self.assertEqual(bst[site]["neg"], 0.0, f"{mode}/b{b_idx}/{site} unexpected neg")

    def test_exact_param_parity_and_causal_invariance(self) -> None:
        inp, mask = self._sample_batch(batch=2, length=16)
        inp_pert = inp.clone()
        inp_pert[:, 8:] = torch.randint(BYTE_OFFSET, VOCAB_SIZE, (2, 8), dtype=torch.int64)

        for steps_t in (1, 4):
            discrete_counts = set()
            for cfg in smoke_arm_configs():
                model = build_allspike_model(cfg, seed=0, n_layers=2, steps=steps_t)
                model.eval()
                if not cfg.get("continuous_ref", False):
                    discrete_counts.add(sum(p.numel() for p in model.parameters() if p.requires_grad))
                with torch.no_grad():
                    l_full, _ = model(inp, mask)
                    l_pert, _ = model(inp_pert, mask)
                    self.assertTrue(
                        torch.equal(l_full[:, :8, :], l_pert[:, :8, :]),
                        f"future leakage in {cfg['name']} (T={steps_t})",
                    )
                    l_pref, _ = model(inp[:, :8], mask[:, :8])
                    self.assertTrue(
                        torch.equal(l_full[:, :8, :], l_pref),
                        f"prefix truncation mismatch in {cfg['name']} (T={steps_t})",
                    )
            self.assertEqual(len(discrete_counts), 1, f"param mismatch for T={steps_t}: {discrete_counts}")

    def test_step0_gradient_flow_all_quantizers_alive(self) -> None:
        """All linear weights AND all UnitRMSQuantizer.rho parameters must receive finite non-zero grad."""
        inp, mask = self._sample_batch(batch=4, length=24)
        tgt = torch.randint(BYTE_OFFSET, VOCAB_SIZE, (4, 24), dtype=torch.int64)
        for name in ("spike:all_B", "spike:all_S", "spike:all_M"):
            cfg = [c for c in smoke_arm_configs() if c["name"] == name][0]
            model = build_allspike_model(cfg, seed=0, n_layers=2, steps=1)
            model.train()
            logits, rl = model(inp, mask)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1)) + 0.5 * rl
            loss.backward()
            for pname, p in model.named_parameters():
                self.assertIsNotNone(p.grad, f"{name}: missing grad on {pname}")
                self.assertTrue(torch.isfinite(p.grad).all().item(), f"{name}: non-finite grad on {pname}")
                self.assertGreater(float(p.grad.abs().sum().item()), 0.0, f"{name}: zero grad on {pname}")

    def test_mixed_signed_downstream_of_binary_does_not_collapse(self) -> None:
        """Signed f1 and D downstream of binary E/A/V must emit balanced negative spikes."""
        inp, mask = self._sample_batch(batch=4, length=24)
        cfgs = {c["name"]: c for c in smoke_arm_configs()}
        for arm_name, check_site in (("spike:+F_ffn", "f1"), ("spike:+D_readout", "D")):
            model = build_allspike_model(cfgs[arm_name], seed=0, n_layers=2, steps=1)
            model.eval()
            with torch.no_grad():
                _, _, stats = model(inp, mask, details=True)
            if check_site == "D":
                ev, ng = stats["deep"]["events"], stats["deep"]["neg"]
            else:
                ev = sum(b["f1"]["events"] for b in stats["blocks"])
                ng = sum(b["f1"]["neg"] for b in stats["blocks"])
            neg_share = ng / max(ev, 1.0)
            self.assertGreater(neg_share, 0.20, f"{arm_name}/{check_site} collapsed: neg_share={neg_share:.3f}")
            self.assertLess(neg_share, 0.80, f"{arm_name}/{check_site} skewed: neg_share={neg_share:.3f}")

    def test_route1_full_17_arms_parity_causality_and_targeted_m(self) -> None:
        arms = route1_full_arm_configs()
        self.assertEqual(len(arms), 17)
        inp, mask = self._sample_batch(batch=2, length=16)
        inp_pert = inp.clone()
        inp_pert[:, 8:] = torch.randint(BYTE_OFFSET, VOCAB_SIZE, (2, 8), dtype=torch.int64)

        discrete_counts = set()
        for cfg in arms:
            model = build_allspike_model(cfg, seed=0, n_layers=2, steps=1)
            model.eval()
            if not cfg.get("continuous_ref", False):
                discrete_counts.add(sum(p.numel() for p in model.parameters() if p.requires_grad))
            with torch.no_grad():
                l_full, _, stats = model(inp, mask, details=True)
                l_pert, _ = model(inp_pert, mask)
                l_pref, _ = model(inp[:, :8], mask[:, :8])
                self.assertTrue(torch.equal(l_full[:, :8, :], l_pert[:, :8, :]), f"leak in {cfg['name']}")
                self.assertTrue(torch.equal(l_full[:, :8, :], l_pref), f"trunc mismatch in {cfg['name']}")

            # Targeted M controls must keep Q/K strictly signed and target site strictly non-negative
            if cfg["name"].startswith("r1:M-"):
                self.assertEqual(cfg["qk_mode"], "signed")
                q_neg = sum(b["q"]["neg"] for b in stats["blocks"])
                self.assertGreater(q_neg, 0.0, f"{cfg['name']} lost Q polarity")
                if cfg["name"] == "r1:M-V":
                    self.assertEqual(sum(b["v"]["neg"] for b in stats["blocks"]), 0.0)
                elif cfg["name"] == "r1:M-F":
                    self.assertEqual(sum(b["f2"]["neg"] for b in stats["blocks"]), 0.0)
                elif cfg["name"] == "r1:M-D":
                    self.assertEqual(stats["deep"]["neg"], 0.0)
        self.assertEqual(len(discrete_counts), 1, f"route1_full param mismatch: {discrete_counts}")

    def test_route1_res4_exact_orthogonality_and_main_effect_recovery(self) -> None:
        """Resolution-IV 8-cell design recovers exact E,A,F,D main effects even with arbitrary 2-way interactions."""
        true_main = {"E": -0.03, "A": -0.02, "F": -0.05, "D": -0.04}
        true_2way = {("E", "A"): 0.013, ("E", "F"): -0.007, ("E", "D"): 0.011, ("A", "F"): -0.005}
        res4_codes = ("BBBB", "BBSS", "BSBS", "BSSB", "SBBS", "SBSB", "SSBB", "SSSS")
        fake_results = []
        for code in res4_codes:
            s = {k: (1.0 if ch == "S" else -1.0) for k, ch in zip(("E", "A", "F", "D"), code)}
            val = 2.0 + 0.5 * sum(true_main[k] * s[k] for k in ("E", "A", "F", "D"))
            val += 0.5 * sum(v * s[a] * s[b] for (a, b), v in true_2way.items())
            fake_results.append({"name": f"r1:{code}", "val": {"nll": val}})
        for name, v in (
            ("r1:S-E", 2.05), ("r1:S-QK", 2.01), ("r1:S-V", 2.03), ("r1:S-F", 2.07), ("r1:S-D", 2.06),
            ("r1:M-V", 2.02), ("r1:M-F", 2.08), ("r1:M-D", 2.05),
        ):
            fake_results.append({"name": name, "val": {"nll": v}})
        out = analyze_route1_full(fake_results)
        for k, expected in true_main.items():
            self.assertAlmostEqual(out["res4_effects_nll"][k], expected, places=12)
        self.assertAlmostEqual(sum(out["res4_var_share"].values()), 1.0, places=12)

    def test_route1_probes_parity_and_unsigned_twin_contract(self) -> None:
        probes = route1_probe_arm_configs()
        self.assertEqual(len(probes), 4)
        inp, mask = self._sample_batch(batch=2, length=16)
        base_params = sum(
            p.numel() for p in build_allspike_model(route1_full_arm_configs()[1], seed=0, n_layers=2, steps=1).parameters()
        )
        for cfg in probes:
            m = build_allspike_model(cfg, seed=0, n_layers=2, steps=1)
            m.eval()
            self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad), base_params)
            with torch.no_grad():
                _, _, stats = m(inp, mask, details=True)
            if cfg["name"] == "r1:P-M-all-noQK":
                # Strictly 100% unsigned {0,+1} everywhere in the entire model!
                self.assertEqual(stats["embed"]["neg"], 0.0)
                self.assertEqual(stats["deep"]["neg"], 0.0)
                for b in stats["blocks"]:
                    for site_d in b.values():
                        self.assertEqual(site_d["neg"], 0.0)


if __name__ == "__main__":
    unittest.main()
