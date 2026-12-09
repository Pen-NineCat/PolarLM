"""Synthetic invariance, gradient semantics, and runner tests for PA2 D3-B."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import tempfile
import unittest

import torch
from torch.nn import functional as F
from polarenc import runner

from polarattn.d3b_retrain import D3BClassifier, D3BJob, VARIANTS
from polarattn.formal_protocol import FormalJob


def _synthetic_batch(vocab_size: int = 32, batch_size: int = 8, max_len: int = 12, seed: int = 99):
    gen = torch.Generator(device='cpu').manual_seed(seed)
    lengths = torch.randint(3, max_len + 1, (batch_size,), generator=gen)
    mask = torch.arange(max_len)[None, :] < lengths[:, None]
    ids = torch.randint(1, vocab_size, (batch_size, max_len), generator=gen) * mask.long()
    labels = torch.randint(0, 2, (batch_size,), generator=gen)
    return ids, mask, labels


def _make_small(variant: str, seed: int = 13) -> D3BClassifier:
    torch.manual_seed(seed)
    random.seed(seed)
    m = D3BClassifier(32, variant=variant, steps=2, width=16, max_len=12, heads=2, ff_width=32)
    ids, mask, _ = _synthetic_batch(seed=101)
    m.calibrate(ids, mask, batch_size=8)
    return m


class TestD3BRetrain(unittest.TestCase):
    def test_exact_init_and_calibration_parity_with_pa2_formal_job(self):
        ids, mask, _ = _synthetic_batch(vocab_size=64, batch_size=8, max_len=64, seed=77)
        torch.manual_seed(0)
        random.seed(0)
        pa2_model = FormalJob(0, 'signed', 'pow2_l1').model(64)
        pa2_model.calibrate(ids, mask, batch_size=8)

        for variant in VARIANTS:
            torch.manual_seed(0)
            random.seed(0)
            d3b_model = D3BJob(0, variant).model(64)
            d3b_model.calibrate(ids, mask, batch_size=8)
            self.assertEqual(list(pa2_model.state_dict().keys()), list(d3b_model.state_dict().keys()))
            for k, v in pa2_model.state_dict().items():
                self.assertTrue(torch.equal(v, d3b_model.state_dict()[k]), f'init mismatch in {variant} at {k}')

    def test_forward_bit_for_bit_parity_across_all_variants(self):
        ids, mask, _ = _synthetic_batch(seed=202)
        base = _make_small('base')
        logits_b, rate_b, stats_b = base(ids, mask, details=True)
        for variant in ('coact_bwd', 'qk_stop_embed'):
            other = _make_small(variant)
            logits_o, rate_o, stats_o = other(ids, mask, details=True)
            self.assertTrue(torch.equal(logits_b, logits_o), f'logits differ for {variant}')
            self.assertTrue(torch.equal(rate_b, rate_o), f'rate_loss differs for {variant}')
            self.assertTrue(torch.equal(stats_b['embed_codes'], stats_o['embed_codes']))
            self.assertTrue(torch.equal(stats_b['deep_codes'], stats_o['deep_codes']))
            self.assertTrue(torch.equal(stats_b['attention']['mixing']['weights'],
                                        stats_o['attention']['mixing']['weights']))

    def test_coact_bwd_exact_gradient_semantics(self):
        ids, mask, labels = _synthetic_batch(seed=303)
        base = _make_small('base')
        coact = _make_small('coact_bwd')

        logits_b, rate_b = base(ids, mask)
        (F.cross_entropy(logits_b, labels) + 0.50 * rate_b).backward()
        logits_c, rate_c = coact(ids, mask)
        (F.cross_entropy(logits_c, labels) + 0.50 * rate_c).backward()

        # Downstream & V gradients must be bit-identical
        w = base.width
        self.assertTrue(torch.equal(base.block.attn.qkv.weight.grad[2 * w:],
                                    coact.block.attn.qkv.weight.grad[2 * w:]))
        self.assertTrue(torch.equal(base.block.attn.out.weight.grad, coact.block.attn.out.weight.grad))
        self.assertTrue(torch.equal(base.block.fc1.weight.grad, coact.block.fc1.weight.grad))
        self.assertTrue(torch.equal(base.deep_projection.weight.grad, coact.deep_projection.weight.grad))
        self.assertTrue(torch.equal(base.head.weight.grad, coact.head.weight.grad))

        # Exact elementwise Jacobian identity on _coact_pow2_weights when cancellation occurs:
        # Construct explicit q, k with 2 same-sign and 2 opposite-sign active coords:
        # A = 2 - 2 = 0 (or 3 - 1 = 2 -> d_act=2, coact=4 -> d_coact=4 -> exact 0.5x grad!).
        from polarattn.d3b_retrain import _coact_pow2_weights
        from polarattn.attention import weight_rows
        q = torch.tensor([[[[[1., 1., 1., -1., 0., 0., 0., 0.]]]]])  # [1,1,1,1,8]
        k = torch.tensor([[[[[1., 1., 1., 1., 0., 0., 0., 0.]]]]])   # score=2 (d_act=2), coact=4 (d_co=4)
        legal = torch.ones((1, 1, 1, 1, 1), dtype=torch.bool)
        s_base = (q @ k.transpose(-2, -1)).detach().requires_grad_(True)
        w_base = weight_rows(s_base, legal, 'pow2_l1', 8)
        w_base.sum().backward()
        s_co = (q @ k.transpose(-2, -1)).detach().requires_grad_(True)
        w_co = _coact_pow2_weights(s_co, q, k, legal, 8)
        w_co.sum().backward()
        self.assertTrue(torch.equal(w_base.detach(), w_co.detach()))
        self.assertAlmostEqual(s_base.grad.item(), 0.5, places=6)   # 1 / d_act = 1/2
        self.assertAlmostEqual(s_co.grad.item(), 0.25, places=6)    # 1 / d_coact = 1/4

    def test_qk_stop_embed_exact_gradient_semantics(self):
        ids, mask, labels = _synthetic_batch(seed=404)
        base = _make_small('base')
        stop = _make_small('qk_stop_embed')

        # CE-only backward comparison
        F.cross_entropy(base(ids, mask)[0], labels).backward()
        F.cross_entropy(stop(ids, mask)[0], labels).backward()

        # Q, K, V, q_rho, k_rho, out, ffn, deep, head CE grads must be bit-identical to base!
        self.assertTrue(torch.equal(base.block.attn.qkv.weight.grad, stop.block.attn.qkv.weight.grad))
        self.assertTrue(torch.equal(base.block.attn.q_quantizer.rho.grad, stop.block.attn.q_quantizer.rho.grad))
        self.assertTrue(torch.equal(base.block.attn.k_quantizer.rho.grad, stop.block.attn.k_quantizer.rho.grad))
        self.assertTrue(torch.equal(base.block.attn.out.weight.grad, stop.block.attn.out.weight.grad))

        # Meanwhile, embed_projection & token_embedding CE grads must exactly match manual Q/K-detached V+res
        ref = _make_small('base')
        ids_p, mask_p = ref._pad_to_width(ids, mask)
        emb = ref.embed(ref._embed_u(ids_p, mask_p), mask_p)[0]
        u_q, u_k, v = ref.block.attn.project(ref.block.attn_norm(emb), mask_p)
        q = ref.block.attn.q_quantizer(u_q, mask_p)[0].detach()
        k = ref.block.attn.k_quantizer(u_k, mask_p)[0].detach()
        ctx, _ = ref.block.attn.mix(q, k, v, mask_p, causal=False)
        mixed = ref.block.attn.out(ctx.transpose(2, 3).flatten(3)).masked_fill(~mask_p[None, :, :, None], 0)
        x = emb + mixed
        x = (x + ref.block.fc2(F.gelu(ref.block.fc1(ref.block.ff_norm(x))))).masked_fill(~mask_p[None, :, :, None], 0)
        deep = ref.deep(ref.deep_projection(x), mask_p)[0]
        pooled = deep.sum(dim=2) / mask.sum(dim=1)[None, :, None]
        F.cross_entropy(ref.head(pooled.transpose(0, 1).flatten(1)), labels).backward()

        self.assertTrue(torch.allclose(stop.embed_projection.weight.grad, ref.embed_projection.weight.grad,
                                       atol=1e-6, rtol=1e-5))
        self.assertTrue(torch.allclose(stop.token_embedding.weight.grad, ref.token_embedding.weight.grad,
                                       atol=1e-6, rtol=1e-5))
        # And strictly different from un-detached base
        self.assertFalse(torch.allclose(stop.embed_projection.weight.grad, base.embed_projection.weight.grad))

    def test_runner_train_pause_and_resume(self):
        @dataclass
        class _Split:
            tokens: torch.Tensor
            mask: torch.Tensor
            labels: torch.Tensor

        @dataclass
        class _Bundle:
            vocab_size: int
            train: _Split
            valid: _Split
            calibration: _Split

        @dataclass(frozen=True)
        class _TinyJob:
            seed: int
            variant: str
            regularizer: float = 0.50
            epochs: int = 1
            batch_size: int = 4

            def model(self, vocab_size: int):
                return D3BClassifier(vocab_size, variant=self.variant, steps=2, width=16, max_len=12, heads=2, ff_width=32)

        tr = _Split(*_synthetic_batch(batch_size=8, seed=1))
        va = _Split(*_synthetic_batch(batch_size=4, seed=2))
        ca = _Split(*_synthetic_batch(batch_size=4, seed=3))
        bundle = _Bundle(32, tr, va, ca)

        for variant in ('coact_bwd', 'qk_stop_embed'):
            with tempfile.TemporaryDirectory() as tmp:
                d_one = Path(tmp) / 'one'
                d_res = Path(tmp) / 'res'
                job = _TinyJob(0, variant)
                self.assertEqual(runner.train(job, bundle, d_one, 'id', torch.device('cpu'), emit=lambda *a, **k: None), 'complete')
                self.assertEqual(runner.train(job, bundle, d_res, 'id', torch.device('cpu'), max_new_steps=1, emit=lambda *a, **k: None), 'paused')
                self.assertEqual(runner.train(job, bundle, d_res, 'id', torch.device('cpu'), emit=lambda *a, **k: None), 'complete')
                c1 = runner.read_checkpoint(d_one, 'id', complete=True)
                c2 = runner.read_checkpoint(d_res, 'id', complete=True)
                for k, v in c1['model'].items():
                    self.assertTrue(torch.equal(v, c2['model'][k]), f'resume mismatch for {variant} at {k}')


if __name__ == '__main__':
    unittest.main()
