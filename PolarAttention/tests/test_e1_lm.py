"""E1-LM causal acceptance tests: window target accounting, strict prefix invariance, and full/prefix equivalence."""

from __future__ import annotations

import unittest

import torch

from polarattn.e1_lm import (
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
    build_e1_model,
    encode_document_windows,
    strip_gutenberg,
)


class TestE1ByteLM(unittest.TestCase):
    def test_window_target_accounting_exact_across_lengths(self) -> None:
        # Short doc (<32), exact boundary (32, 64), and multi-chunk doc (100)
        for length in (1, 15, 31, 32, 33, 63, 64, 100):
            body = bytes([(i * 17 + 65) % 256 for i in range(length)])
            inp, tgt, vm, tm = encode_document_windows(body, window_len=64, stride=32)
            # Every body byte and EOS must be scored exactly once; BOS and PAD never scored
            scored = tgt[tm].tolist()
            expected = [b + BYTE_OFFSET for b in body] + [EOS_ID]
            self.assertEqual(scored, expected, f"target mismatch for length={length}")
            self.assertFalse((tm & ~vm).any().item())
            self.assertFalse((tgt[tm] == PAD_ID).any().item())
            self.assertFalse((tgt[tm] == BOS_ID).any().item())
            # Window 0 always starts with BOS
            self.assertEqual(inp[0, 0].item(), BOS_ID)

    def test_causal_prefix_invariance_and_step_equivalence(self) -> None:
        torch.manual_seed(42)
        inp = torch.randint(BYTE_OFFSET, VOCAB_SIZE, (2, 24), dtype=torch.int64)
        inp[:, 0] = BOS_ID
        mask = torch.ones((2, 24), dtype=torch.bool)
        mask[1, 18:] = False
        inp[1, 18:] = PAD_ID

        inp_future_perturbed = inp.clone()
        inp_future_perturbed[:, 10:] = torch.randint(BYTE_OFFSET, VOCAB_SIZE, (2, 14), dtype=torch.int64)
        inp_future_perturbed[1, 18:] = PAD_ID

        param_counts = {}
        for kind, qk, mp in (
            ("zero_attn", "continuous", "softmax"),
            ("uniform_causal", "continuous", "softmax"),
            ("v2", "continuous", "softmax"),
            ("v2", "signed", "sinh_cosh"),
            ("v2", "magnitude", "sinh_cosh"),
            ("v2", "binary", "sinh_cosh"),
            ("v2", "signed", "softmax"),
            ("v2", "signed", "sinh_cosh_pow2_t"),
            ("v2", "signed", "sinh_cosh_intshift"),
            ("v1", "signed", "pow2_l1"),
        ):
            model = build_e1_model(kind, qk, mp, seed=0, n_layers=2)
            model.eval()
            if kind in ("v2", "v1") and qk != "continuous":
                param_counts[(kind, qk, mp)] = sum(p.numel() for p in model.parameters() if p.requires_grad)

            with torch.no_grad():
                logits_full, _ = model(inp, mask)
                logits_pert, _ = model(inp_future_perturbed, mask)
                # Strict zero future leakage: positions 0..9 must be bit-identical!
                self.assertTrue(
                    torch.equal(logits_full[:, :10, :], logits_pert[:, :10, :]),
                    f"future leakage detected for {kind}:{qk}x{mp}",
                )
                # Truncated prefix forward (L=10) must match full forward (L=24) at positions 0..9!
                logits_pref, _ = model(inp[:, :10], mask[:, :10])
                self.assertTrue(
                    torch.equal(logits_full[:, :10, :], logits_pref),
                    f"prefix truncation mismatch for {kind}:{qk}x{mp}",
                )

        # All discrete v2 and v1 arms must have strictly identical trainable parameter count
        self.assertEqual(len(set(param_counts.values())), 1, f"param mismatch: {param_counts}")

    def test_strip_gutenberg(self) -> None:
        raw = "\ufeffHeader\r\n*** START OF THIS PROJECT GUTENBERG EBOOK TEST ***\r\nHello world.\r\n*** END OF THIS PROJECT GUTENBERG EBOOK TEST ***\r\nFooter"
        self.assertEqual(strip_gutenberg(raw), "Hello world.")

    def test_place8_exact_param_parity_and_causal_invariance(self) -> None:
        torch.manual_seed(7)
        inp = torch.randint(BYTE_OFFSET, VOCAB_SIZE, (2, 16), dtype=torch.int64)
        inp[:, 0] = BOS_ID
        mask = torch.ones((2, 16), dtype=torch.bool)
        inp_pert = inp.clone()
        inp_pert[:, 8:] = torch.randint(BYTE_OFFSET, VOCAB_SIZE, (2, 8), dtype=torch.int64)

        counts = set()
        for em in ("binary", "signed"):
            for am in ("binary", "signed"):
                for dm in ("binary", "signed"):
                    m = build_e1_model("v2", am, "exp2_intshift", seed=0, n_layers=2, embed_mode=em, deep_mode=dm)
                    m.eval()
                    counts.add(sum(p.numel() for p in m.parameters() if p.requires_grad))
                    with torch.no_grad():
                        l1, _ = m(inp, mask)
                        l2, _ = m(inp_pert, mask)
                        self.assertTrue(torch.equal(l1[:, :8, :], l2[:, :8, :]))
        self.assertEqual(len(counts), 1, f"place8 parameter parity broken: {counts}")


if __name__ == "__main__":
    unittest.main()
