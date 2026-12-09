"""Synthetic D1 audit checks; no checkpoints or dataset files are read."""

from copy import deepcopy
import json
import math
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from polarattn.replay_metrics import ReplayMetrics, contrast_values, validate_metrics


def _fixture(lengths=(1, 3, 8, 32), *, device='cpu', steps=2, heads=2, head_width=2, length=32):
    b, width = len(lengths), heads * head_width
    valid = torch.arange(length, device=device)[None] < torch.tensor(lengths, device=device)[:, None]
    keys = valid.sum(dim=-1)[None, :, None, None].expand(steps, b, heads, length) * valid[None, :, None, :]
    legal, one, multi = keys > 0, keys == 1, keys > 1
    empty = torch.zeros_like(keys)
    embed = torch.ones((steps, b, length, width), device=device).masked_fill(~valid[None, :, :, None], 0)
    cutoff = torch.ones((steps, 1, 1, 1), device=device)
    logits = ((0, 0, 2, -1), (1, 1, 1, 0))
    traces = []
    for i in range(2):
        # Native has two opposite score signs when there are multiple keys;
        # the branch swaps them. The sole positive becomes zero on singleton rows.
        rows = SimpleNamespace(
            key_count=keys, score_pos=(legal if i == 0 else multi).long(), score_neg=multi.long(),
            score_zero=(keys - multi.long() - (legal if i == 0 else multi).long()),
            zero_score=one if i else torch.zeros_like(legal),
            score_changed=multi.long() * 2 + one.long() if i else empty,
            score_sign_changed=multi.long() * 2 + one.long() if i else empty,
            score_abs_sum=(multi.double() * 2 + (one if i == 0 else 0)),
            score_sum=(one.double() if i == 0 else empty.double()),
            l1=(multi if i else legal).double(), cancellation=(torch.zeros_like(legal) if i else multi).double(),
        )
        vector = torch.ones(head_width, device=device)
        vector[:2] = torch.tensor([3., 4.], device=device)
        context = (-(multi[..., None] * vector) if i else legal[..., None] * vector).masked_fill(~legal[..., None], 1e20)
        mixed = (embed * (4 if i else 2)).masked_fill(~valid[None, :, :, None], 1e20)
        residual = embed + mixed
        deep_u = torch.ones_like(embed).masked_fill(~valid[None, :, :, None], torch.nan)
        deep_u[:, i % b, 0, 0] = 2
        deep_codes = (deep_u > cutoff).float()
        pooled = torch.full((b, steps * width), 2. * i, device=device)
        z = torch.tensor(logits[i], dtype=torch.float32, device=device)
        z = z.repeat(math.ceil(b / len(z)))[:b]
        traces.append(SimpleNamespace(
            rows=rows, context=context, mixed=mixed, residual=residual, deep_u=deep_u,
            deep_codes=deep_codes, pooled=pooled, logits=torch.stack((torch.zeros_like(z), z), dim=1),
            changed_k=4 * i, active_k=8 * i,
        ))
    labels = torch.tensor([0, 1, 1, 0], dtype=torch.long, device=device).repeat(math.ceil(b / 4))[:b]
    return traces, labels, {'valid_mask': valid, 'deep_threshold': cutoff, 'embed_codes': embed}


def _run(lengths=(1, 3, 8, 32), **kw):
    accumulator = ReplayMetrics(seed=5, base='pow2_l1', branch='fold_both')
    traces, labels, shared = _fixture(lengths, **kw)
    accumulator.update(*traces, labels, **shared)
    return accumulator.finalize()


def _slice_variant(variant, start, stop):
    return SimpleNamespace(**{
        k: v[:, start:stop] if k in ('context', 'mixed', 'residual', 'deep_u', 'deep_codes')
        else v[start:stop] if k in ('pooled', 'logits')
        else SimpleNamespace(**{key: item[:, start:stop] for key, item in vars(v).items()}) if k == 'rows'
        else v * (stop - start) // 4 for k, v in vars(variant).items()
    })


class ReplayMetricsTest(TestCase):
    def test_buckets_propagation_and_paired_receipts(self):
        report = _run()
        self.assertEqual((report['seed'], report['base'], report['branch']), (5, 'pow2_l1', 'fold_both'))
        self.assertEqual(report['empty_query_rows'], 4 * (128 - 44))
        self.assertEqual(report['valid_tokens'], 44)
        for key, length in zip(('1', '2-7', '8-31', '32+'), (1, 3, 8, 32), strict=True):
            with self.subTest(key=key):
                b = report['length_buckets'][key]
                self.assertEqual(b['rows'], 4 * length)
                self.assertEqual(b['legal_pairs'], 4 * length**2)
                self.assertEqual(b['score_changed'], b['score_sign_changed'])
                self.assertEqual(b['score_changed'], 4 if length == 1 else 8 * length)
                self.assertEqual(b['native']['score_positive'], 4 * length)
                self.assertEqual(b['branch']['score_positive'], 0 if length == 1 else 4 * length)
                self.assertEqual(b['native']['mean_abs_row_mass'], 1)
                self.assertEqual(b['branch']['mean_abs_row_mass'], 0 if length == 1 else 1)
                self.assertEqual(b['native']['mean_cancellation'], 0 if length == 1 else 1)
                self.assertEqual(b['branch']['mean_cancellation'], 0)
                self.assertAlmostEqual(b['native']['mean_context_rms'], 5 / math.sqrt(2), places=6)
                if length == 1:
                    self.assertEqual(b['branch']['zero_score_rows'], 4)
                    self.assertEqual(b['paired']['context_cosine_undefined'], 4)
                    self.assertIsNone(b['paired']['mean_context_cosine'])
                else:
                    self.assertEqual(b['paired']['context_cosine_defined'], 4 * length)
                    self.assertAlmostEqual(b['paired']['mean_context_cosine'], -1, places=6)
                    self.assertAlmostEqual(b['paired']['mean_context_shift_rms'], math.sqrt(50), places=6)
                self.assertEqual(b['output']['rows'], 2 * length)
                self.assertEqual(b['output']['native']['projected_rms'], 2)
                self.assertEqual(b['output']['branch']['residual_rms'], 5)
                self.assertEqual(b['output']['branch']['projected_to_residual_input_rms'], 4)
                self.assertEqual(b['output']['branch']['projected_to_residual_rms'], .8)
        deep = report['deep']
        self.assertEqual((deep['crossing_up'], deep['crossing_down'], deep['threshold_crossings']), (2, 2, 4))
        self.assertEqual((deep['hard_flip_up'], deep['hard_flip_down'], deep['hard_flips']), (2, 2, 4))
        cls = report['classification']
        self.assertEqual(cls['native']['score_groups'], [[-1., 0, 1], [0., 1, 1], [2., 1, 0]])
        self.assertEqual(cls['branch']['score_groups'], [[0., 0, 1], [1., 2, 1]])
        self.assertEqual(cls['native']['auroc_numerator'], 7)
        self.assertEqual(cls['native']['auroc_denominator'], 8)
        self.assertEqual(cls['branch']['auroc'], .75)
        self.assertEqual((cls['native']['correct'], cls['branch']['correct']), (3, 3))
        self.assertAlmostEqual(cls['branch']['nll'], math.log1p(math.exp(-1)) * .75 + .25 + math.log(2) * .25)
        self.assertAlmostEqual(cls['branch']['error_nll'], 1 + math.log1p(math.exp(-1)))
        paired = cls['paired']
        self.assertEqual((paired['correct_to_error'], paired['error_to_correct'], paired['prediction_flips']), (1, 1, 2))
        self.assertEqual((paired['prediction_flip_to_positive'], paired['prediction_flip_to_negative']), (2, 0))
        self.assertEqual((paired['mean_abs_margin_shift'], paired['mean_signed_margin_shift'], paired['mean_abs_margin_change']), (1., .5, 0.))
        self.assertAlmostEqual(paired['mean_pooled_shift_rms'], 2., places=6)
        self.assertEqual(report['k_permutation'], {'changed': 4, 'active': 8, 'changed_fraction': .5})
        values = contrast_values(report)
        self.assertAlmostEqual(values['mean_abs_row_mass'], 43 / 44)
        self.assertEqual(values['deep_hard_flip_rate'], 4 / (44 * 2 * 4))
        self.assertEqual(values['context_cosine_undefined_rate'], 1 / 44)
        validate_metrics(json.loads(json.dumps(report, allow_nan=False)), n_rows=4)

    def test_streaming_and_report_tamper_detection(self):
        traces, labels, shared = _fixture()
        a = ReplayMetrics(seed=5, base='pow2_l1', branch='fold_both')
        for start, stop in ((0, 2), (2, 4)):
            a.update(*[_slice_variant(v, start, stop) for v in traces], labels[start:stop],
                     valid_mask=shared['valid_mask'][start:stop], deep_threshold=shared['deep_threshold'],
                     embed_codes=shared['embed_codes'][:, start:stop])
        report = a.finalize()
        joint = _run()
        for k in ('seed', 'base', 'branch', 'classification', 'k_permutation', 'deep'):
            self.assertEqual(report[k], joint[k])
        for key, value in contrast_values(joint).items():
            self.assertAlmostEqual(contrast_values(report)[key], value)
        for path, bad_value in (
            (('classification', 'branch', 'auroc_numerator'), 7),
            (('classification', 'branch', 'score_groups'), [[1., 2, 1], [0., 0, 1]]),
            (('classification', 'paired', 'correct_to_error'), 0),
            (('length_buckets', '2-7', 'native', 'score_zero'), 0),
            (('deep', 'crossing_down'), 0),
            (('k_permutation', 'changed_fraction'), .6),
        ):
            corrupt = deepcopy(report)
            node = corrupt
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = bad_value
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_metrics(corrupt, n_rows=4)

    def test_exact_binary64_margin_and_missing_class(self):
        traces, labels, shared = _fixture((1, 3))
        for v in traces:
            v.logits = torch.tensor([[1e-8, 1.], [0., 1.]], dtype=torch.float32)
        for target in (torch.tensor([1, 0]), torch.tensor([1, 1])):
            a = ReplayMetrics(seed=0, base='pow2_l1', branch='native')
            a.update(traces[0], traces[0], target, **shared)
            report = a.finalize()
            endpoint = report['classification']['branch']
            self.assertLess(endpoint['score_groups'][0][0], 1.)
            self.assertEqual(endpoint['score_groups'][1][0], 1.)
            self.assertEqual(endpoint['auroc'], 0. if target[1] == 0 else None)
            self.assertEqual(report['classification']['paired']['prediction_flips'], 0)
            self.assertIsNone(report['length_buckets']['8-31']['native']['mean_context_rms'])
            self.assertIsNone(report['length_buckets']['32+']['output']['native']['projected_rms'])

    def test_zero_residual_and_bad_numeric_inputs(self):
        traces, labels, shared = _fixture()
        shared['embed_codes'].zero_()
        for v in traces:
            v.context.zero_()
            v.residual.zero_()
            v.logits.mul_(1000)
        a = ReplayMetrics(seed=5, base='pow2_l1', branch='fold_both')
        a.update(*traces, labels, **shared)
        report = a.finalize()
        bucket = report['length_buckets']['2-7']
        self.assertEqual(bucket['paired']['context_cosine_defined'], 0)
        self.assertIsNone(bucket['output']['branch']['projected_to_residual_rms'])
        self.assertIsNone(bucket['output']['branch']['projected_to_residual_input_rms'])
        self.assertEqual(report['classification']['branch']['error_nll'], 1000.)
        for field in ('context', 'logits', 'deep_u'):
            traces, labels, shared = _fixture()
            setattr(traces[1], field, torch.full_like(getattr(traces[1], field), float('nan')))
            a = ReplayMetrics(seed=5, base='pow2_l1', branch='fold_both')
            a.update(*traces, labels, **shared)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'nonfinite|invalid replay'):
                a.finalize()

    @skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_full_shape_matches_cpu(self):
        # Full formal tensor shapes; comparisons still use synthetic values only.
        params = dict(steps=4, heads=4, head_width=32, length=64)
        lengths = (1, 7, 31, 64) * 16
        cpu = _run(lengths, **params)
        gpu = _run(lengths, device='cuda', **params)
        for k in ('classification', 'k_permutation', 'deep', 'empty_query_rows'):
            self.assertEqual(cpu[k], gpu[k])
        for key, value in contrast_values(cpu).items():
            self.assertAlmostEqual(contrast_values(gpu)[key], value, places=6)
