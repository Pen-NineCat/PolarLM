"""Unit tests for D4 structured binding datasets and anti-leakage controls."""

from __future__ import annotations

from collections import Counter
import unittest

import torch

from polarattn.d4_binding import build_arm_model, build_d4_content, build_d4_signed, build_d4_swap


class TestD4Binding(unittest.TestCase):
    def test_d4_swap_exact_bow_twin_identity_and_label_balance(self) -> None:
        ds = build_d4_swap(n_train_twins=128, n_val_twins=32, seed=11)
        for tokens, mask, labels in (
            (ds.train_tokens, ds.train_mask, ds.train_labels),
            (ds.val_tokens, ds.val_mask, ds.val_labels),
        ):
            self.assertEqual(len(labels) % 2, 0)
            self.assertAlmostEqual(labels.float().mean().item(), 0.5, places=6)
            for i in range(0, len(labels), 2):
                self.assertEqual(labels[i].item(), 1)
                self.assertEqual(labels[i + 1].item(), 0)
                t_pos = tokens[i][mask[i]].tolist()
                t_neg = tokens[i + 1][mask[i + 1]].tolist()
                # Exact same multiset of tokens (exact BoW identity!)
                self.assertEqual(Counter(t_pos), Counter(t_neg))
                self.assertEqual(len(t_pos), len(t_neg))

    def test_d4_content_exact_quad_marginal_balance(self) -> None:
        ds = build_d4_content(n_train_quads=64, n_val_quads=16, seed=22)
        for tokens, mask, labels in (
            (ds.train_tokens, ds.train_mask, ds.train_labels),
            (ds.val_tokens, ds.val_mask, ds.val_labels),
        ):
            self.assertEqual(len(labels) % 4, 0)
            self.assertAlmostEqual(labels.float().mean().item(), 0.5, places=6)
            pos_counts: Counter[int] = Counter()
            neg_counts: Counter[int] = Counter()
            for i in range(0, len(labels), 4):
                self.assertEqual(labels[i : i + 4].tolist(), [1, 0, 0, 1])
                q_pos = Counter()
                q_neg = Counter()
                for j in range(4):
                    seq = tokens[i + j][mask[i + j]].tolist()
                    if labels[i + j].item() == 1:
                        q_pos.update(seq)
                        pos_counts.update(seq)
                    else:
                        q_neg.update(seq)
                        neg_counts.update(seq)
                # Within every single 4-tuple, every token occurs equally in y=1 and y=0!
                self.assertEqual(q_pos, q_neg)
            self.assertEqual(pos_counts, neg_counts)

    def test_d4_signed_exact_oct_marginal_balance(self) -> None:
        ds = build_d4_signed(n_train_octs=32, n_val_octs=8, seed=44)
        for tokens, mask, labels in (
            (ds.train_tokens, ds.train_mask, ds.train_labels),
            (ds.val_tokens, ds.val_mask, ds.val_labels),
        ):
            self.assertEqual(len(labels) % 8, 0)
            self.assertAlmostEqual(labels.float().mean().item(), 0.5, places=6)
            pos_counts: Counter[int] = Counter()
            neg_counts: Counter[int] = Counter()
            for i in range(0, len(labels), 8):
                o_pos = Counter()
                o_neg = Counter()
                for j in range(8):
                    seq = tokens[i + j][mask[i + j]].tolist()
                    if labels[i + j].item() == 1:
                        o_pos.update(seq)
                        pos_counts.update(seq)
                    else:
                        o_neg.update(seq)
                        neg_counts.update(seq)
                self.assertEqual(o_pos, o_neg)
            self.assertEqual(pos_counts, neg_counts)

    def test_control_models_zero_and_uniform_attention_semantics(self) -> None:
        ds = build_d4_swap(n_train_twins=8, n_val_twins=4, seed=33)
        z_model = build_arm_model("zero_attn", "continuous", "softmax", vocab_size=ds.vocab_size, max_len=ds.max_len, seed=0)
        u_model = build_arm_model("uniform_attn", "continuous", "softmax", vocab_size=ds.vocab_size, max_len=ds.max_len, seed=0)
        z_model.calibrate(ds.train_tokens, ds.train_mask, batch_size=8)
        u_model.calibrate(ds.train_tokens, ds.train_mask, batch_size=8)

        x = torch.randn((4, 3, ds.max_len, 128))
        m = ds.val_mask[:3]
        z_out, z_rate, _ = z_model.block.attn(x, m)
        self.assertTrue((z_out == 0).all().item())
        self.assertEqual(z_rate.item(), 0.0)

        u_out, u_rate, _ = u_model.block.attn(x, m)
        self.assertEqual(u_rate.item(), 0.0)
        # Uniform attention output must be identical across all valid positions within each sample
        for b in range(3):
            valid_idx = m[b].nonzero(as_tuple=False).squeeze(-1)
            ref = u_out[:, b, valid_idx[0], :]
            for idx in valid_idx[1:]:
                self.assertTrue(torch.allclose(u_out[:, b, idx, :], ref, atol=1e-6))
            invalid_idx = (~m[b]).nonzero(as_tuple=False).squeeze(-1)
            if invalid_idx.numel():
                self.assertTrue((u_out[:, b, invalid_idx, :] == 0).all().item())


if __name__ == "__main__":
    unittest.main()
