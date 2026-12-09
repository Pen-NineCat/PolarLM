"""Synthetic CPU/CUDA tests for the PA-F context-only extraction site."""

from contextlib import ExitStack
import os
import unittest
from unittest.mock import patch

import torch
from polarattn import paf_features
from polarattn.attention import weight_rows
from polarattn.model import PAClassifier
from polarattn.paf_features import extract_pair


def _inputs(device='cpu', *, formal=False, rows=3):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(21)
        dims = {} if formal else dict(steps=2, width=12, heads=3, max_len=9, ff_width=15)
        model = PAClassifier(25, qk_mode='signed', mapping='pow2_l1', **dims)
    with torch.no_grad():
        # Both tails active; embedding, positions, thresholds and V are shared.
        model.block.attn.q_quantizer.rho.fill_(-1.25)
        model.block.attn.k_quantizer.rho.fill_(-1.4)
    model = model.to(device).eval()
    if formal:
        col = torch.arange(64, device=device)[None, :]
        row = torch.arange(rows, device=device)[:, None]
        mask = col <= row % 64
        ids = ((row + 3 * col) % 24 + 1).masked_fill(~mask, 0)
    else:
        ids = torch.tensor([[1, 2, 3, 4, 5], [6, 0, 7, 0, 0], [0, 8, 0, 0, 9]], device=device)
        mask = torch.tensor([[True, True, True, True, True], [True, False, True, False, False],
                             [False, True, False, False, True]], device=device)
    return model, ids, mask


class PAFFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    @torch.no_grad()
    def _check_native_trace(self, model, ids, mask):
        versions = [(value, value._version) for value in (*model.parameters(), *model.buffers())]
        rng = torch.random.get_rng_state()
        result = extract_pair(model, ids, mask, check_native=True)
        self.assertEqual(result.signed.shape, (len(ids), model.steps * model.width))
        self.assertEqual(result.folded.shape, result.signed.shape)
        self.assertEqual(result.signed.dtype, torch.float32)
        self.assertEqual(result.folded.device, ids.device)
        self.assertFalse(result.signed.requires_grad)
        self.assertTrue(result.signed.is_contiguous() and result.folded.is_contiguous())
        self.assertFalse(torch.equal(result.signed, result.folded))
        self.assertIsNotNone(result.counts.native_context_max_abs)
        self.assertLessEqual(result.counts.native_context_max_abs, 1e-6)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertFalse(model.training)
        self.assertTrue(all(value._version == before for value, before in versions))

        # Cross-check against the frozen end-to-end attention trace at exactly
        # its native projection and BMM shapes, including internal PAD width.
        padded_ids, padded_mask = model._pad_to_width(ids, mask)
        _, _, details = model(padded_ids, padded_mask, details=True)
        trace = details['attention']
        q, k, v = (trace[key] for key in ('q', 'k', 'v'))
        self.assertTrue((q < 0).any().item() and (k < 0).any().item())
        signed_ctx = trace['context']
        legal = trace['mixing']['legal'][None, :, None]
        folded_score = q.abs() @ k.abs().transpose(-2, -1)
        folded_ctx = weight_rows(folded_score, legal, 'pow2_l1', q.shape[-1]) @ v
        for got, ctx in zip(result[:2], (signed_ctx, folded_ctx), strict=True):
            # Explicit per-row selection is an independent pooling oracle.
            expected = torch.stack([ctx[:, row, :, valid, :].mean(-2).reshape(-1)
                                    for row, valid in enumerate(padded_mask)])
            torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(result.counts.rows, len(ids))
        self.assertEqual(result.counts.legal_queries, mask.sum().item())
        self.assertEqual(result.counts.legal_pairs, mask.sum(-1).square().sum().item())
        for name in ('q', 'k'):
            torch.testing.assert_close(getattr(result.counts, f'{name}_events'), trace[f'{name}_stats']['event'])

        # Even invalid, out-of-vocabulary PAD values must not leak to either arm.
        dirty = ids.masked_fill(~mask, torch.iinfo(ids.dtype).max)
        changed = extract_pair(model, dirty, mask)
        self.assertIsNone(changed.counts.native_context_max_abs)
        self.assertTrue(torch.equal(result.signed, changed.signed))
        self.assertTrue(torch.equal(result.folded, changed.folded))

    def test_cpu_trace_counts_and_pad(self):
        self._check_native_trace(*_inputs())
        model, ids, mask = _inputs()
        short = extract_pair(model, ids, mask)
        padded = extract_pair(model, *model._pad_to_width(ids, mask))
        self.assertTrue(torch.equal(short.signed, padded.signed))
        self.assertTrue(torch.equal(short.folded, padded.folded))

    @torch.no_grad()
    def _check_tied_scores(self, device, *, formal=False):
        model, _, _ = _inputs(device, formal=formal)
        attn = model.block.attn
        ids = torch.tensor([[1, 0, 2, 0, 3], [0, 4, 0, 0, 0]], device=device)
        mask = ids.ne(0)
        shape = (attn.steps, 2, attn.heads, model.max_len, attn.head_width)
        uq, uk, v = (torch.zeros(shape, device=device) for _ in range(3))
        uq[:, 0, :, 0, :2] = torch.tensor([4., 4.], device=device)
        uq[:, 0, :, 2, :2] = torch.tensor([4., -4.], device=device)
        uq[:, 0, :, 4, 0] = attn.q_quantizer.theta  # exact threshold ties -> zero
        uq[:, 0, :, 4, 1] = -attn.q_quantizer.theta
        uk[:, 0, :, 0, :2] = torch.tensor([4., -4.], device=device)
        uk[:, 0, :, 2, :2] = torch.tensor([0., 4.], device=device)
        uk[:, 0, :, 4, :2] = torch.tensor([4., 0.], device=device)
        uq[:, 1, :, 1, 0], uk[:, 1, :, 1, 0] = 4., -4.
        v[:, 0, :, 0, :2] = torch.tensor([2., 4.], device=device)
        v[:, 0, :, 2, :2] = torch.tensor([6., 10.], device=device)
        v[:, 0, :, 4, :2] = torch.tensor([14., 18.], device=device)
        v[:, 1, :, 1, :2] = torch.tensor([3., 7.], device=device)
        scale = (1 + torch.arange(attn.steps * attn.heads, device=device)).reshape(attn.steps, attn.heads, 1)
        v *= scale[:, None, :, None, :]
        with patch.object(attn, 'project', return_value=(uq, uk, v)) as project:
            result = extract_pair(model, ids, mask, check_native=True)
        project.assert_called_once()
        # Signed score rows [0,1,1], [2,-1,1], [0,0,0]; folded rows
        # [2,1,1], [2,1,1], [0,0,0]. The legal all-zero row still counts
        # in the mean. The signed tie is neither broken nor softmaxed.
        for actual, expected in ((result.signed, [[13./3, 6.], [-3., -7.]]),
                                 (result.folded, [[4., 6.], [3., 7.]])):
            ordered = torch.zeros((2, attn.steps, attn.heads, attn.head_width), device=device)
            ordered[..., :2] = scale[None] * torch.tensor(expected, device=device)[:, None, None]
            torch.testing.assert_close(actual, ordered.flatten(1), atol=1e-6, rtol=1e-5)
        self.assertEqual((result.counts.legal_queries, result.counts.legal_pairs), (4, 10))
        for events in (result.counts.q_events, result.counts.k_events):
            self.assertTrue((events == 5).all().item())

    def test_cpu_ties_zero_rows_and_slot_head_channel_order(self):
        self._check_tied_scores('cpu')

    def test_only_frozen_prefix_runs_even_with_native_gate(self):
        model, ids, mask = _inputs()
        block, attn = model.block, model.block.attn
        with ExitStack() as stack:
            for module in (model, block, attn, attn.out, block.ff_norm, block.fc1, block.fc2,
                           model.deep_projection, model.deep, model.head):
                stack.enter_context(patch.object(module, 'forward', side_effect=AssertionError('old suffix called')))
            profiled = ((model.embed, 'forward'), (block.attn_norm, 'forward'), (attn, 'project'),
                        (attn.q_quantizer, 'forward'), (attn.k_quantizer, 'forward'), (attn, 'mix'))
            calls = [stack.enter_context(patch.object(obj, name, wraps=getattr(obj, name)))
                     for obj, name in profiled]
            extract_pair(model, ids, mask)
            self.assertEqual([call.call_count for call in calls], [1, 1, 1, 1, 1, 0])
            extract_pair(model, ids, mask, check_native=True)
            self.assertEqual([call.call_count for call in calls], [2, 2, 2, 2, 2, 1])

    def test_output_can_train_new_head_without_prefix_gradients(self):
        model, ids, mask = _inputs()
        with torch.inference_mode():
            result = extract_pair(model, ids, mask)
        for features in result[:2]:
            self.assertFalse(features.is_inference())
            head = torch.nn.Linear(model.steps * model.width, 2)
            head(features).square().sum().backward()
            self.assertIsNotNone(head.weight.grad)
            self.assertGreater(head.weight.grad.count_nonzero().item(), 0)
        self.assertTrue(all(param.grad is None for param in model.parameters()))

    def test_fails_closed_on_native_context_mismatch(self):
        model, ids, mask = _inputs()
        attn = model.block.attn
        native = attn.mix

        def shifted(*args, **kwargs):
            ctx, trace = native(*args, **kwargs)
            return ctx + 0.1, trace

        with patch.object(attn, 'mix', side_effect=shifted):
            with self.assertRaisesRegex(RuntimeError, 'native context parity'):
                extract_pair(model, ids, mask, check_native=True)

    def test_fails_closed_on_negative_folded_score_or_pad_leak(self):
        model, ids, mask = _inputs()
        context = paf_features._context

        def negative_folded_score(*args):
            ctx, scores, weights = context(*args)
            if (args[0] >= 0).all() and (args[1] >= 0).all():
                scores[..., 0, 0] = -1
            return ctx, scores, weights

        with patch.object(paf_features, '_context', side_effect=negative_folded_score):
            with self.assertRaisesRegex(RuntimeError, 'nonnegative folded scores'):
                extract_pair(model, ids, mask)

        attn = model.block.attn
        project = attn.project

        def dirty_pad(x, valid):
            q, k, v = project(x, valid)
            return q, k, v.masked_fill(~valid[None, :, None, :, None], 1)

        with patch.object(attn, 'project', side_effect=dirty_pad):
            with self.assertRaisesRegex(RuntimeError, 'PAD stays zero'):
                extract_pair(model, ids, mask)

    def test_rejects_unfit_model_and_invalid_batches(self):
        model, ids, mask = _inputs()
        with self.assertRaisesRegex(ValueError, 'eval mode'):
            extract_pair(model.train(), ids, mask)
        model.eval()
        with self.assertRaisesRegex(ValueError, 'at least one valid token'):
            extract_pair(model, ids, torch.zeros_like(mask))
        with self.assertRaisesRegex(ValueError, 'at most 64'):
            extract_pair(model, ids[0].expand(65, -1), mask[0].expand(65, -1))
        with self.assertRaisesRegex(ValueError, 'boolean'):
            extract_pair(model, ids, mask, check_native=1)
        with self.assertRaisesRegex(ValueError, 'signed pow2_l1'):
            extract_pair(PAClassifier(25, qk_mode='signed', mapping='softmax').eval(), ids, mask)
        with torch.no_grad():
            model.block.attn.qkv.bias[-1] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite'):
            extract_pair(model, ids, mask)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not available')
    def test_cuda_formal_batch_tail_and_ties(self):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        was_deterministic = torch.are_deterministic_algorithms_enabled()
        was_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            self._check_native_trace(*_inputs('cuda', formal=True, rows=64))
            self._check_native_trace(*_inputs('cuda', formal=True, rows=3))
            self._check_tied_scores('cuda', formal=True)
        finally:
            torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn)


if __name__ == '__main__':
    unittest.main()
