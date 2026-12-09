"""D1 intervention and frozen-classifier replay tests; all inputs are synthetic."""

import os
import unittest
from unittest.mock import patch

import torch
from polarattn.attention import weight_rows
from polarattn.model import PAClassifier
from polarattn.replay_kernel import (
    D1A_VARIANTS,
    D1B_VARIANTS,
    PERMUTATION_SEEDS,
    _d1a_weights,
    _native_weights,
    _permute_k,
    _weight_trace,
    replay_batch,
)

MAPPINGS = ("pow2_l1", "max_gap2", "softmax")


def _model_inputs(mapping, device="cpu"):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model = PAClassifier(25, qk_mode="signed", mapping=mapping, steps=2,
                             width=12, heads=2, max_len=7, ff_width=13)
    with torch.no_grad():
        # Ensure both tails are exercised in this small fixture.
        model.block.attn.q_quantizer.rho.fill_(-1.4)
        model.block.attn.k_quantizer.rho.fill_(-1.4)
        model.deep.rho.fill_(-1.1)
    ids = torch.tensor([[1, 8, 2, 123, 5], [19, 12, 24, 21, 17], [200, 7, 201, 202, 203]], device=device)
    mask = torch.tensor([[True, True, True, False, True], [True, True, True, True, True],
                         [False, True, False, False, False]], device=device)
    return model.to(device).eval(), ids, mask, torch.tensor([23, 7, 101])


class FixedScoreTests(unittest.TestCase):
    def test_factorial_absolute_p_exact_l1_and_native_zero_handling(self):
        # One mixed-sign row with non-pow2 L1, one legal zero row, an empty
        # row, and a finite-width extreme cancellation row.
        scores = torch.tensor([[2., -1., 0., 0.], [0., 0., 0., 0.],
                               [0., 0., 0., 0.], [62., -62., 0., 0.]])
        legal = torch.tensor([[True, True, True, False], [True, True, True, False],
                              [False, False, False, False], [True, True, False, False]])
        p = torch.tensor([.5, -.25, 0., 0.])
        x = torch.tensor([.5, .0625, .125, 0.])
        mp, mx = .75, .6875
        expected = {
            "mass_p_shape_p": p, "mass_x_shape_p": mx * p / mp,
            "mass_p_shape_x": mp * x / mx, "mass_x_shape_x": x,
            "abs_p": p.abs(), "exact_l1": torch.tensor([2. / 3., -1. / 3., 0., 0.]),
        }
        for mapping in MAPPINGS:
            with self.subTest(mapping=mapping):
                native = weight_rows(scores, legal, mapping, 62)
                result = dict(_d1a_weights(scores, legal, native, mapping))
                self.assertEqual(tuple(result), D1A_VARIANTS[:-1] if mapping == "softmax" else D1A_VARIANTS)
                for name, oracle in expected.items():
                    weights = result[name]
                    torch.testing.assert_close(weights[0], oracle, atol=0, rtol=1e-7)
                    self.assertTrue(torch.equal(weights[1], native[1]))
                    self.assertEqual(weights[~legal].count_nonzero().item(), 0)
                    self.assertTrue(torch.isfinite(weights).all().item())
                self.assertEqual(result["mass_x_shape_x"][3, 1].item(), 2. ** -125)
                torch.testing.assert_close(result["exact_l1"][3], torch.tensor([.5, -.5, 0., 0.]), atol=0, rtol=0)
                for name, mass in (("mass_p_shape_p", mp), ("mass_x_shape_p", mx),
                                   ("mass_p_shape_x", mp), ("mass_x_shape_x", mx)):
                    self.assertAlmostEqual(_weight_trace(result[name])[0][0].item(), mass)
                self.assertEqual(_weight_trace(result["mass_p_shape_p"])[1][3].item(), 124. / 128.)
                self.assertEqual(_weight_trace(result["abs_p"])[1][3].item(), 0.)
                if mapping != "softmax":
                    toggle = result["zero_toggle"]
                    self.assertTrue(torch.equal(toggle[[0, 2, 3]], native[[0, 2, 3]]))
                    target = [.5, .5, .5, 0.] if mapping == "pow2_l1" else [0., 0., 0., 0.]
                    torch.testing.assert_close(toggle[1], torch.tensor(target), atol=0, rtol=0)


class SignPermutationTests(unittest.TestCase):
    def test_support_tail_rng_and_physical_row_identity(self):
        generator = torch.Generator().manual_seed(116)
        k = torch.randint(-1, 2, (2, 3, 2, 13, 3), generator=generator).float()
        k[1, 1, 0, :, 1].abs_()  # single-tail channel cannot change
        k[..., -2:, :] = 0       # PAD suffix
        row_ids = torch.tensor([2, 966, 74])
        rng = torch.random.get_rng_state()
        results = [_permute_k(k, row_ids, 23, draw) for draw in PERMUTATION_SEEDS]
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertEqual(len({value.numpy().tobytes() for value in results}), 4)
        for draw, shuffled in zip(PERMUTATION_SEEDS, results, strict=True):
            self.assertFalse(torch.equal(shuffled, k))
            self.assertTrue(torch.equal(shuffled != 0, k != 0))
            for code in (-1, 1):
                self.assertTrue(torch.equal((shuffled == code).sum(-2), (k == code).sum(-2)))
            self.assertTrue(torch.equal(shuffled[1, 1, 0, :, 1], k[1, 1, 0, :, 1]))
            self.assertTrue(torch.equal(shuffled, _permute_k(k, row_ids, 23, draw)))
            order = torch.tensor([2, 0, 1])
            self.assertTrue(torch.equal(shuffled[:, order], _permute_k(k[:, order], row_ids[order], 23, draw)))
            self.assertTrue(torch.equal(shuffled[:, 1:2], _permute_k(k[:, 1:2], row_ids[1:2], 23, draw)))
            self.assertFalse(torch.equal(shuffled, _permute_k(k, row_ids, 24, draw)))


class BatchReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    @torch.no_grad()
    def _check_replays(self, device):
        for mapping in MAPPINGS:
            with self.subTest(mapping=mapping, device=device):
                model, ids, mask, row_ids = _model_inputs(mapping, device)
                before = {key: value.clone() for key, value in model.state_dict().items()}
                replay = replay_batch(model, ids, mask, row_ids=row_ids, seed=55, query_chunk_size=2)
                native = replay.original
                logits, _, ref = model(ids, mask, details=True)
                self.assertTrue(torch.equal(native.logits, logits))
                self.assertTrue(torch.equal(native.deep_codes, ref["deep_codes"]))
                self.assertTrue(torch.equal(replay.embed_codes, ref["embed_codes"]))
                self.assertTrue(torch.equal(replay.deep_threshold.flatten(), model.deep.theta))
                self.assertTrue(torch.equal(replay.valid_mask, mask))
                self.assertIs(replay.d1b["original"], native)
                self.assertEqual(tuple(replay.d1b), D1B_VARIANTS)
                self.assertEqual(tuple(replay.d1a), D1A_VARIANTS[:-1] if mapping == "softmax" else D1A_VARIANTS)
                if mapping in MAPPINGS[:2]:
                    self.assertIs(replay.d1a["mass_p_shape_p" if mapping == "pow2_l1" else "mass_x_shape_x"], native)
                self.assertTrue(all(v for v in replay.checks.values() if isinstance(v, bool)))
                self.assertTrue(all(v == 0. for v in replay.checks.values() if isinstance(v, float)))
                for key, value in model.state_dict().items():
                    self.assertTrue(torch.equal(before[key], value), key)

                trace = ref["attention"]
                q, k, v = trace["q"], trace["k"], trace["v"]
                legal = trace["mixing"]["legal"][None, :, None]
                native_scores = trace["mixing"]["scores"]
                nkeys = legal.sum(-1).expand_as(native_scores[..., 0])
                self.assertTrue(torch.equal(native.rows.key_count, nkeys))
                self.assertTrue(torch.equal(native.context, trace["context"]))
                self.assertTrue(torch.equal(native.residual, replay.embed_codes + native.mixed))
                self.assertEqual(native.rows.score_changed.count_nonzero().item(), 0)
                self.assertEqual(native.rows.score_sign_changed.count_nonzero().item(), 0)
                self.assertTrue(((q @ k.transpose(-2, -1)).abs() != q.abs() @ k.abs().transpose(-2, -1)).any().item())
                for name, qb, kb in (("fold_q", q.abs(), k), ("fold_k", q, k.abs()),
                                     ("fold_both", q.abs(), k.abs())):
                    branch = replay.d1b[name]
                    score = (qb @ kb.transpose(-2, -1)).masked_fill(~legal, 0)
                    expected = weight_rows(score, legal, mapping, q.shape[-1]) @ v
                    torch.testing.assert_close(branch.context, expected, atol=1e-6, rtol=1e-5)
                    self.assertTrue(torch.equal(branch.rows.score_changed, (score != native_scores).sum(-1)))
                    self.assertTrue(torch.equal(branch.rows.score_sign_changed,
                                                (score.sign() != native_scores.sign()).sum(-1)))
                    self.assertTrue(torch.equal(branch.rows.score_abs_sum, score.abs().sum(-1)))
                    self.assertTrue(torch.equal(branch.rows.score_min[nkeys == 0], torch.zeros_like(score[..., 0][nkeys == 0])))
                for name in D1B_VARIANTS[-4:]:
                    branch = replay.d1b[name]
                    self.assertEqual(branch.active_k, k.count_nonzero().item())
                    self.assertGreater(branch.changed_k, 0)
                    self.assertLessEqual(branch.changed_k, branch.active_k)
                    self.assertEqual(branch.changed_k % 2, 0)
                for branch in replay.d1a.values():
                    self.assertTrue(torch.equal(branch.rows.score_sum, native.rows.score_sum))
                    self.assertTrue(torch.equal(branch.rows.score_sign_changed, native.rows.score_sign_changed))
                    retained = ~native.rows.zero_score if branch is replay.d1a.get("zero_toggle") else native.rows.zero_score
                    self.assertTrue(torch.equal(branch.context[retained], native.context[retained]))

    def test_cpu_replays(self):
        self._check_replays("cpu")

    @torch.no_grad()
    def test_legal_zero_rows_and_empty_pad_rows_through_suffix(self):
        for mapping in MAPPINGS:
            with self.subTest(mapping=mapping):
                model, ids, mask, row_ids = _model_inputs(mapping)
                model.block.attn.qkv.weight[:model.width].zero_()
                model.block.attn.qkv.bias[:model.width].zero_()
                replay = replay_batch(model, ids, mask, row_ids=row_ids, seed=55, query_chunk_size=2)
                native = replay.original
                legal_rows = native.rows.key_count > 0
                self.assertTrue(torch.equal(native.rows.zero_score, legal_rows))
                self.assertEqual(native.context[~legal_rows].count_nonzero().item(), 0)
                for name in D1A_VARIANTS[:-1]:
                    self.assertTrue(torch.equal(replay.d1a[name].context, native.context))
                    self.assertTrue(torch.equal(replay.d1a[name].logits, native.logits))
                if mapping == "softmax":
                    self.assertTrue(torch.equal(native.rows.l1[legal_rows], torch.ones_like(native.rows.l1[legal_rows])))
                else:
                    alternate = replay.d1a["zero_toggle"]
                    zero, half = (native, alternate) if mapping == "pow2_l1" else (alternate, native)
                    self.assertEqual(zero.context.count_nonzero().item(), 0)
                    self.assertGreater(half.context[legal_rows].count_nonzero().item(), 0)
                    self.assertTrue(torch.equal(half.rows.l1, half.rows.key_count.to(torch.float32) / 2))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda_replays(self):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        was_deterministic = torch.are_deterministic_algorithms_enabled()
        was_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            self._check_replays("cuda")
        finally:
            torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn)

    def test_fail_closed_on_nonfinite_and_identity_mismatch(self):
        model, ids, mask, row_ids = _model_inputs("pow2_l1")
        with torch.no_grad():
            model.head.bias[0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "finite"):
            replay_batch(model, ids, mask, row_ids=row_ids, seed=55)
        with torch.no_grad():
            model.head.bias[0] = 0
        with patch("polarattn.replay_kernel._native_weights", side_effect=lambda *args: .5 * _native_weights(*args)):
            with self.assertRaisesRegex(RuntimeError, "native_continuous"):
                replay_batch(model, ids, mask, row_ids=row_ids, seed=55)

    def test_rejects_bad_batch_contract(self):
        model, ids, mask, row_ids = _model_inputs("pow2_l1")
        for bad in (torch.tensor([2, 2, 3]), torch.tensor([2., 3., 4.]), torch.tensor([2, 3, -1]), torch.tensor([2])):
            with self.assertRaisesRegex(ValueError, "row_ids"):
                replay_batch(model, ids, mask, row_ids=bad, seed=55)
        with self.assertRaisesRegex(ValueError, "seed"):
            replay_batch(model, ids, mask, row_ids=row_ids, seed=-1)
        with self.assertRaisesRegex(ValueError, "chunk"):
            replay_batch(model, ids, mask, row_ids=row_ids, seed=55, query_chunk_size=0)
        with self.assertRaisesRegex(ValueError, "eval mode"):
            replay_batch(model.train(), ids, mask, row_ids=row_ids, seed=55)


if __name__ == "__main__":
    unittest.main()
