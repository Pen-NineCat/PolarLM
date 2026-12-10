"""Unit tests for MultiNLI v2 encoding, slice detection, and anti-shortcut controls."""

from __future__ import annotations

import unittest

import torch

from polarattn.mnli_v2 import (
    MAX_LEN,
    MNLISplit,
    _content_overlap,
    _encode_split,
    _has_negation,
    build_mnli_model,
    tokenize,
)


class TestMNLIV2(unittest.TestCase):
    def test_tokenize_negation_and_overlap(self) -> None:
        p = tokenize("The man isn't sleeping on the sofa.")
        h = tokenize("The man is sleeping on the sofa.")
        self.assertTrue(_has_negation(p))
        self.assertFalse(_has_negation(h))
        self.assertGreaterEqual(_content_overlap(p, h), 0.5)

    def test_encode_split_masks_and_hyp_only_invariance(self) -> None:
        vocab = {"the": 3, "dog": 4, "runs": 5, "fast": 6, "cat": 7, "sleeps": 8, "not": 9}
        rows = [
            (["the", "dog", "runs", "fast"], ["the", "dog", "runs"], 0, "fiction"),
            (["the", "cat", "sleeps"], ["the", "dog", "runs"], 2, "slate"),
            (["the", "dog", "not", "runs"], ["the", "dog", "runs"], 2, "travel"),
        ]
        split = _encode_split("toy", rows, vocab)
        self.assertEqual(split.tokens.shape, (3, MAX_LEN))
        # Premise mask and hyp mask must be strictly disjoint and inside valid_mask
        self.assertFalse((split.prem_mask & split.hyp_mask).any().item())
        self.assertTrue((split.prem_mask <= split.valid_mask).all().item())
        self.assertTrue((split.hyp_mask <= split.valid_mask).all().item())
        # Row 0 & 2 have high overlap, Row 2 has negation asymmetry
        self.assertTrue(split.high_overlap[0].item())
        self.assertFalse(split.high_overlap[1].item())
        self.assertTrue(split.neg_asym[2].item())
        self.assertFalse(split.neg_asym[0].item())

        # hyp_only model MUST produce bit-identical logits when premise changes completely!
        hyp_model = build_mnli_model("hyp_only", "continuous", "softmax", vocab_size=20, seed=0, n_layers=2)
        hyp_model.calibrate(split, max_rows=3, batch_size=3)
        hyp_model.eval()
        with torch.no_grad():
            logits, _ = hyp_model(split.tokens, split.valid_mask, split.seg_ids, split.prem_mask, split.hyp_mask)
        # Rows 0, 1, 2 share the exact same hypothesis ("the dog runs") with different
        # premises AND different premise lengths: ctrl:hyp_only must be invariant!
        self.assertEqual(logits.shape, (3, 3))
        self.assertTrue(torch.allclose(logits[0], logits[1], atol=1e-6))
        self.assertTrue(torch.allclose(logits[0], logits[2], atol=1e-6))

    def test_v2_and_v1_models_forward_backward_and_param_parity(self) -> None:
        vocab = {f"w{i}": i + 3 for i in range(15)}
        rows = [
            (["w0", "w1", "w2", "w3"], ["w1", "w2"], 0, "fiction"),
            (["w4", "w5", "w6"], ["w7", "w8", "w9"], 1, "slate"),
            (["w1", "w2", "w10"], ["w1", "w11"], 2, "travel"),
            (["w3", "w4", "w5"], ["w3", "w5"], 0, "government"),
        ]
        split = _encode_split("toy", rows, vocab)
        p_counts = {}
        for kind, qk, mp in (
            ("v2", "signed", "sinh_cosh"),
            ("v2", "signed", "sinh_cosh_pow2_t"),
            ("v2", "magnitude", "sinh_cosh"),
            ("v2", "binary", "sinh_cosh"),
            ("v2", "signed", "softmax"),
            ("v1", "signed", "pow2_l1"),
        ):
            m = build_mnli_model(kind, qk, mp, vocab_size=32, seed=0, n_layers=2)
            m.calibrate(split, max_rows=4, batch_size=4)
            p_counts[(kind, qk, mp)] = sum(p.numel() for p in m.parameters() if p.requires_grad)
            logits, rate = m(split.tokens, split.valid_mask, split.seg_ids, split.prem_mask, split.hyp_mask)
            loss = torch.nn.functional.cross_entropy(logits, split.labels) + 0.5 * rate
            loss.backward()
            self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(len(set(p_counts.values())), 1, f"param parity broken: {p_counts}")


if __name__ == "__main__":
    unittest.main()
