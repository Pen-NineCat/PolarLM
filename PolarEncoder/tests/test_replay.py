"""Synthetic mechanism diagnostics; no dataset files or leave-out labels needed."""

import json
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from polarenc.data import DataSplit
from polarenc.model import PolarClassifier
from polarenc.replay import replay_model


def fixture():
    # Deliberately not sorted by sample ID, has interior PAD and a short tail batch.
    ids = torch.tensor([80, 20, 50, 90, 10])
    tokens = torch.tensor([[1, 0, 2], [3, 4, 0], [5, 0, 0], [4, 2, 1], [2, 1, 3]])
    return DataSplit(ids=ids, tokens=tokens, mask=tokens.ne(0), labels=torch.tensor([0, 1, 0, 1, 1]))


class _Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('table', torch.tensor([
            [[1, 1, 1], [-1, -1, -1]],  # PAD is masked out, including for permutation.
            [[-1, 1, 0], [1, 0, -1]],
            [[1, 1, 0], [-1, 0, 1]],
            [[0, 1, 0], [0, 0, -1]],
            [[1, 0, 0], [0, 0, 0]],
            [[-1, 0, 0], [-1, 0, 0]],
        ], dtype=torch.float32))
        self.normal_batches = []
        self.replayed = []

    def embed_spikes(self, ids, mask):
        return self.table[ids].permute(2, 0, 1, 3).masked_fill(~mask[None, :, :, None], 0)

    @staticmethod
    def _read(spikes):
        weighted = spikes * torch.tensor([1., 2., 4.], device=spikes.device)[None, None, :, None]
        value = weighted.sum(dim=(0, 2, 3))
        return torch.stack((value, -value), dim=-1)

    def from_embed(self, spikes, mask):
        self.replayed.append(spikes.cpu().clone())
        return self._read(spikes)

    def forward(self, ids, mask):
        self.normal_batches.append(len(ids))
        # The diagnostic doesn't depend on the number of non-logit outputs.
        return self._read(self.embed_spikes(ids, mask)), None, {}


class _DeepProbe(_Probe):
    def __init__(self):
        super().__init__()
        self.deep_batches = []

    @staticmethod
    def _deep(spikes):
        deep = spikes.clone()
        deep[:, :, 1] = deep[:, :, 1].clamp_min(0)
        return deep

    def deep_spikes(self, spikes, mask):
        self.deep_batches.append(len(mask))
        return self._deep(spikes)

    def from_deep(self, spikes, mask):
        return self._read(spikes)

    def from_embed(self, spikes, mask):
        return self._read(self._deep(spikes))

    def forward(self, ids, mask):
        return self._read(self._deep(self.embed_spikes(ids, mask))), None


class ReplayTests(unittest.TestCase):
    def test_each_permutation_uses_canonical_token_order_and_fixed_shape(self):
        data, model = fixture(), _Probe()
        report = replay_model(model, data, 2, 'cpu')
        self.assertEqual(report['site'], 'embed')
        self.assertEqual(model.normal_batches, [2, 2, 1])
        self.assertEqual([x.shape[1] for x in model.replayed], [2, 2, 1] * 18)
        self.assertEqual(report['original_match']['logits_max_abs_shift'], 0)
        self.assertEqual(report['valid_tokens'], int(data.mask.sum()))
        self.assertEqual([rep['seed'] for rep in report['shuffles']], list(range(300, 316)))
        json.dumps(report, allow_nan=False)

        original = model.embed_spikes(data.tokens, data.mask)
        nonzero = int(original.count_nonzero())
        self.assertEqual(report['nonzero_codes'], nonzero)
        self.assertTrue(torch.equal(torch.cat(model.replayed[:3], dim=1), original))
        self.assertTrue(torch.equal(torch.cat(model.replayed[3:6], dim=1), original.abs()))
        original_logits = model._read(original).double()
        sorted_positions = [(b, p) for b in data.ids.argsort().tolist() for p in range(data.tokens.shape[1])
                            if data.mask[b, p]]
        for i, rep in enumerate(report['shuffles']):
            expected = original.clone()
            for t, c in np.ndindex((2, 3)):
                positions = [(b, p) for b, p in sorted_positions if original[t, b, p, c] != 0]
                signs = [int(original[t, b, p, c]) for b, p in positions]
                rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([rep['seed'], t, c])))
                for (b, p), sign in zip(positions, rng.permutation(signs), strict=True):
                    expected[t, b, p, c] = int(sign)
            actual = torch.cat(model.replayed[(i + 2) * 3:(i + 3) * 3], dim=1)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(actual.ne(0), original.ne(0)))
            self.assertTrue(torch.equal((actual < 0).sum((1, 2)), (original < 0).sum((1, 2))))
            self.assertEqual(rep['changed_signs'], int((actual != original).sum()))
            self.assertEqual(rep['changed_sign_rate'], rep['changed_signs'] / nonzero)
            logits = model._read(expected).double()
            prediction = logits.argmax(-1)
            self.assertEqual(rep['correct'], int((prediction == data.labels).sum()))
            self.assertEqual(rep['prediction_flips'], int((prediction != original_logits.argmax(-1)).sum()))
            self.assertAlmostEqual(rep['nll'], float(F.cross_entropy(logits, data.labels)))
            self.assertEqual(rep['logits_max_abs_shift'], float((logits - original_logits).abs().max()))
        no_space = {(cell['t'], cell['c']): cell['symbol_classes'] for cell in report['no_permutation_space']}
        self.assertEqual(no_space, {(0, 1): 1, (0, 2): 0, (1, 1): 0})
        rates = [rep['changed_sign_rate'] for rep in report['shuffles']]
        self.assertEqual(report['shuffle_ranges']['changed_sign_rate'], [min(rates), max(rates)])
        self.assertEqual(report['fold']['changed_signs'], int((original < 0).sum()))

    def test_embedding_recomputes_deep_but_deep_replay_leaves_upstream_alone(self):
        data = fixture()
        shallow_model = _DeepProbe()
        shallow = replay_model(shallow_model, data, 2, 'cpu')
        self.assertEqual(shallow_model.deep_batches, [2, 2, 1] * 18)
        other = shallow['fold']['other_site_activity']
        self.assertEqual(other['site'], 'deep')
        self.assertTrue(any(change > 0 for change in other['delta_rate_by_step']))

        deep_model = _DeepProbe()
        deep = replay_model(deep_model, data, 2, 'cpu', site='deep')
        self.assertEqual(deep_model.deep_batches, [2, 2, 1])  # run upstream once for capture
        for effect in [deep['fold'], *deep['shuffles']]:
            other = effect['other_site_activity']
            self.assertEqual(other['site'], 'embed')
            self.assertEqual(other['delta_rate_by_step'], [0, 0])
        self.assertGreater(deep['fold']['changed_signs'], 0)

    def test_stop_mid_diagnostic_then_restart_and_zero_event_report(self):
        data, model = fixture(), _Probe()
        self.assertIsNone(replay_model(model, data, 2, 'cpu', lambda: len(model.replayed) >= 7))
        self.assertEqual(len(model.replayed), 7)
        self.assertTrue(model.training)
        self.assertEqual(replay_model(model, data, 2, 'cpu'), replay_model(_Probe(), data, 2, 'cpu'))
        model.table.zero_()
        zero = replay_model(model, data, 2, 'cpu')
        self.assertEqual(zero['nonzero_codes'], 0)
        self.assertIsNone(zero['fold']['changed_sign_rate'])
        self.assertIsNone(zero['shuffle_ranges']['changed_sign_rate'])
        self.assertTrue(all(cell['symbol_classes'] == 0 for cell in zero['no_permutation_space']))

    def test_original_mismatch_is_not_hidden(self):
        class BadReplay(_Probe):
            def from_embed(self, spikes, mask):
                return super().from_embed(spikes, mask) + 1

        with self.assertRaisesRegex(AssertionError, 'original-code replay differs'):
            replay_model(BadReplay(), fixture(), 2, 'cpu')

    def test_classifier_original_replay_on_each_available_device(self):
        devices = ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',)
        for device in devices:
            with self.subTest(device=device), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(42)
                model = PolarClassifier(6, 'signed', 'signed', steps=2, width=8, max_len=3, heads=2, ff_width=12)
                model.to(device).eval()
                for site in ('embed', 'deep'):
                    report = replay_model(model, fixture(), 2, device, site=site)
                    self.assertLessEqual(report['original_match']['logits_max_abs_shift'], 1e-6)
                    self.assertFalse(model.training)


def setUpModule():
    global _thread_count
    _thread_count = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_thread_count)
