"""Unit and synthetic invariance tests for PA2 D3-A gradient & displacement audit."""
from __future__ import annotations

import copy
import math
import unittest

import torch
from torch.nn import functional as F

from polarattn import d3a_grad_audit
from polarattn.model import PAClassifier


def _synthetic_batches(vocab_size: int = 32, n_batches: int = 3, batch_size: int = 6, max_len: int = 8):
    gen = torch.Generator(device='cpu').manual_seed(12345)
    batches = []
    for _ in range(n_batches):
        lengths = torch.randint(2, max_len + 1, (batch_size,), generator=gen)
        mask = torch.arange(max_len)[None, :] < lengths[:, None]
        ids = torch.randint(1, vocab_size, (batch_size, max_len), generator=gen) * mask.long()
        labels = torch.randint(0, 2, (batch_size,), generator=gen)
        batches.append((ids, mask, labels))
    return batches


def _small_model(qk_mode: str, mapping: str, seed: int = 7) -> PAClassifier:
    torch.manual_seed(seed)
    model = PAClassifier(
        32, qk_mode=qk_mode, mapping=mapping,
        steps=2, width=16, max_len=8, heads=2, ff_width=32,
    )
    batches = _synthetic_batches(n_batches=2)
    ids = torch.cat([b[0] for b in batches], dim=0)
    mask = torch.cat([b[1] for b in batches], dim=0)
    model.calibrate(ids, mask, batch_size=6)
    return model


class TestD3AGradAudit(unittest.TestCase):
    def test_parameter_partition_and_linearity_all_four_arms(self):
        batches = _synthetic_batches()
        for qk_mode, mapping in (
            ('signed', 'pow2_l1'),
            ('magnitude', 'pow2_l1'),
            ('signed', 'max_gap2'),
            ('binary', 'pow2_l1'),
        ):
            model = _small_model(qk_mode, mapping)
            before = {k: v.clone() for k, v in model.state_dict().items()}
            res = d3a_grad_audit.audit_snapshot(model, batches, regularizer=0.50)

            # Model must not be mutated
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v, before[k]), f'model mutated at {k}')

            self.assertLessEqual(res['global']['max_linearity_rel_err'], 1e-5)
            self.assertLessEqual(res['global']['max_partition_rel_err'], 1e-5)

            # Sum of squared-norm shares across all 15 groups must equal 1.0
            total_share = sum(res['groups'][g]['sq_share'] for g in d3a_grad_audit.GROUP_NAMES)
            self.assertAlmostEqual(total_share, 1.0, places=5)

            # Binary Q/K must have zero negative-branch CE gradient
            if qk_mode == 'binary':
                self.assertEqual(res['branches']['q']['neg_ce_grad_l2'], 0.0)
                self.assertEqual(res['branches']['k']['neg_ce_grad_l2'], 0.0)
            else:
                self.assertGreaterEqual(res['branches']['q']['neg_win_rate'], 0.0)
                self.assertGreaterEqual(res['branches']['k']['neg_win_rate'], 0.0)

    def test_zero_norm_cosine_denominator_is_handled_cleanly(self):
        batches = _synthetic_batches(n_batches=2)
        model = _small_model('signed', 'pow2_l1')
        # regularizer=0.0 makes g_fr identically zero -> cosine denominator is zero on every batch
        res = d3a_grad_audit.audit_snapshot(model, batches, regularizer=0.0)
        self.assertIsNone(res['global']['global_cos_ce_fr'])
        self.assertEqual(res['global']['global_cos_valid_batches'], 0)
        for g in d3a_grad_audit.GROUP_NAMES:
            self.assertIsNone(res['groups'][g]['cos_ce_fr'])
            self.assertEqual(res['groups'][g]['cos_ce_fr_valid_batches'], 0)
            self.assertEqual(res['groups'][g]['fr_zero_batches'], 2)

    def test_simulated_adamw_update_matches_torch_adamw_cold_and_warm(self):
        batches = _synthetic_batches(n_batches=3)
        for warm_steps in (0, 2):
            model = _small_model('signed', 'pow2_l1', seed=11)
            opt = torch.optim.AdamW(
                model.optimizer_groups(), lr=d3a_grad_audit.LR,
                betas=d3a_grad_audit.BETAS, eps=d3a_grad_audit.EPS,
                foreach=False, fused=False,
            )
            for i in range(warm_steps):
                x, valid, y = batches[i]
                opt.zero_grad(set_to_none=True)
                logits, rloss = model(x, valid)
                (F.cross_entropy(logits, y) + 0.50 * rloss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
                opt.step()

            opt_state = copy.deepcopy(opt.state_dict()) if warm_steps > 0 else None
            probe_batch = [batches[-1]]
            res = d3a_grad_audit.audit_snapshot(model, probe_batch, regularizer=0.50, opt_state=opt_state)

            # Now take the real AdamW step on a clone and compare exact per-group L2 update norms
            model_clone = copy.deepcopy(model)
            opt_clone = torch.optim.AdamW(
                model_clone.optimizer_groups(), lr=d3a_grad_audit.LR,
                betas=d3a_grad_audit.BETAS, eps=d3a_grad_audit.EPS,
                foreach=False, fused=False,
            )
            if opt_state is not None:
                opt_clone.load_state_dict(copy.deepcopy(opt_state))
            before = {k: v.clone() for k, v in model_clone.state_dict().items()}
            x, valid, y = probe_batch[0]
            opt_clone.zero_grad(set_to_none=True)
            logits, rloss = model_clone(x, valid)
            (F.cross_entropy(logits, y) + 0.50 * rloss).backward()
            torch.nn.utils.clip_grad_norm_(model_clone.parameters(), 1.0, foreach=False)
            opt_clone.step()

            disp = d3a_grad_audit.parameter_displacement(model, model_clone.state_dict())
            for g in d3a_grad_audit.GROUP_NAMES:
                sim_l2 = res['groups'][g]['adamw_update_l2']
                real_l2 = disp[g]['disp_l2']
                self.assertTrue(
                    math.isclose(sim_l2, real_l2, rel_tol=1e-4, abs_tol=1e-7),
                    f'warm={warm_steps} group={g}: sim={sim_l2:.8e} vs real={real_l2:.8e}',
                )

    def test_parameter_displacement_zero_and_known_shift(self):
        model = _small_model('signed', 'pow2_l1')
        zero_disp = d3a_grad_audit.parameter_displacement(model, model.state_dict())
        for g in d3a_grad_audit.GROUP_NAMES:
            self.assertEqual(zero_disp[g]['disp_l2'], 0.0)

        shifted = {k: v.clone() for k, v in model.state_dict().items()}
        shifted['block.attn.qkv.bias'][:model.width] += 1.0  # Q bias only (length=width)
        disp = d3a_grad_audit.parameter_displacement(model, shifted)
        self.assertAlmostEqual(disp['attn_q']['disp_l2'], math.sqrt(model.width), places=6)
        self.assertEqual(disp['attn_k']['disp_l2'], 0.0)
        self.assertEqual(disp['attn_v']['disp_l2'], 0.0)


if __name__ == '__main__':
    unittest.main()
