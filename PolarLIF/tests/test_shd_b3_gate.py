"""CPU-only fixtures for B3-M; no original SHD files or accelerator needed."""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ptc_lif import shd_b3_gate as gate
from ptc_lif.shd import _run_dir
from ptc_lif.shd_train import CALIBRATED_VARIANT, RunConfig, _Classifier, _evaluate, load_best


def _source_config(seed):
    return RunConfig('event', seed, 4, channels=2, hidden=2, classes=2)


class _CalibrationCache:
    kind, fingerprint, steps, channels = 'train', 'synthetic-b1', 2, 2

    def __init__(self):
        self.train_ids = np.arange(2102, 0, -2, dtype=np.int64)
        bits = np.tile(np.array([1, 0, 0, 1], dtype=np.uint8), (2103, 1))
        self.packed = np.packbits(bits, axis=1, bitorder='little')
        self._packed = self
        self.requests = []

    def __getitem__(self, ids):
        if not set(ids).issubset(self.train_ids):
            raise AssertionError('calibration opened a non-training sample')
        self.requests.extend(ids)
        return self.packed[ids]

    def __getattr__(self, name):
        raise AssertionError(f'calibration must not access cache.{name}')


def _checkpoint(b1, cache, seed, amplitude, **overrides):
    config = _source_config(seed)
    model = _Classifier(config)
    best = {name: torch.zeros_like(value) for name, value in model.state_dict().items()}
    with torch.no_grad():
        model.input.weight.copy_(torch.tensor([[amplitude, 0.], [0., 40.]]))
    state = {'schema_version': 1, 'config': asdict(config), 'status': 'complete',
             'device': 'cpu', 'dataset_fingerprint': cache.fingerprint, 'epoch': 60,
             'next_batch': 0, 'model': model.state_dict(), 'best_model': best, 'best_epoch': 1}
    state.update(overrides)
    path = _run_dir(b1, 'pilot', config) / 'latest.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    return path


class CalibrationTest(unittest.TestCase):
    def test_hash_collision_uses_numeric_id_order_and_subset_must_be_full(self):
        ids = [*range(2047, 0, -2)]
        with patch.object(gate.hashlib, 'sha256') as sha:
            sha.return_value.digest.return_value = b'collision'
            self.assertEqual(gate._calibration_ids([2049, *ids]), sorted(ids))
        with self.assertRaisesRegex(ValueError, '1024 training IDs'):
            gate._calibration_ids(ids[:-1])

    def test_uses_hashed_train_subset_and_final_models_and_excludes_last_step(self):
        cache = _CalibrationCache()
        expected_ids = sorted(cache.train_ids.tolist(), key=lambda i: (
            hashlib.sha256(('B3-cal-v1:' + str(i)).encode('ascii')).hexdigest(), i))[:1024]
        self.assertNotEqual(sorted(expected_ids), expected_ids)
        with tempfile.TemporaryDirectory() as temporary, patch.object(gate, '_source_config', _source_config):
            b1 = Path(temporary)
            paths = [_checkpoint(b1, cache, seed, amplitude)
                     for seed, amplitude in ((100, 1.), (101, -2.), (102, 4.))]
            result = gate.calibrate(b1, cache, torch.device('cpu'), lambda: None)
            self.assertEqual(result['ids'], expected_ids)
            self.assertEqual(cache.requests, expected_ids * 3)
            self.assertEqual(result['source_checkpoints'], [
                {'seed': seed, 'path': path.relative_to(b1).as_posix(), 'epoch': 60,
                 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'events_by_channel': [1024, 0]}
                for seed, path in zip(range(100, 103), paths)])
        self.assertEqual(result['train_fingerprint'], cache.fingerprint)
        self.assertEqual(result['checkpoint_weight_key'], 'model')
        self.assertEqual(result['events_by_channel'], [3072, 0])
        self.assertEqual(result['pooled_events'], 3072)
        self.assertEqual(result['fallback_channels'], [1])
        self.assertEqual(result['q10'], [0., 0.])
        self.assertEqual(result['q90'], [math.log(4)] * 2)
        self.assertEqual(result['m'], [float(np.float32(math.log(4) / 2))] * 2)
        self.assertEqual(result['h'], [float(np.float32(math.log(4) / (2 * math.atanh(.8))))] * 2)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_interpolation_fallback_scale_floor_and_failure(self):
        values = np.arange(1024, dtype=np.float64) / 1024
        scarce = np.full(1023, 3., dtype=np.float64)
        result = gate._calibration_summary([values, scarce])
        self.assertEqual(result['fallback_channels'], [1])
        self.assertEqual(result['q10'], [1023 * .1 / 1024, 2046 * .1 / 1024])
        self.assertEqual(result['q90'], [1023 * .9 / 1024, 3.])
        self.assertAlmostEqual(math.tanh((result['q10'][1] - result['m'][1]) / result['h'][1]), -.8, places=6)
        small = gate._calibration_summary([values * .01, np.array([], dtype=np.float64)])
        self.assertEqual(small['scale_floor_channels'], [0, 1])
        self.assertEqual(small['h'], [.25, .25])
        with self.assertRaisesRegex(ValueError, 'pooled firing events'):
            gate._calibration_summary([values[:-1]])
        for bad in (np.inf, np.nan):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'non-finite'):
                gate._calibration_summary([values, np.array([bad])])

    def test_rejects_incomplete_or_incompatible_sources_and_stops_at_batch_boundary(self):
        cache = _CalibrationCache()
        with tempfile.TemporaryDirectory() as temporary, patch.object(gate, '_source_config', _source_config):
            b1 = Path(temporary)
            for field, value in (('status', 'paused'), ('epoch', 59), ('next_batch', 1),
                                 ('dataset_fingerprint', 'other'), ('device', 'cuda:0')):
                with self.subTest(field=field):
                    _checkpoint(b1, cache, 100, 2., **{field: value})
                    with self.assertRaisesRegex(ValueError, 'incomplete or incompatible'):
                        gate.calibrate(b1, cache, 'cpu', lambda: None)
            _checkpoint(b1, cache, 100, float('nan'))
            with self.assertRaisesRegex(ValueError, 'non-finite'):
                gate.calibrate(b1, cache, 'cpu', lambda: None)
            self.assertEqual(cache.requests, [])
            _checkpoint(b1, cache, 100, 2.)
            self.assertIsNone(gate.calibrate(b1, cache, 'cpu', lambda: bool(cache.requests)))
            self.assertEqual(len(cache.requests), 128)


class _ValidationCache:
    kind, fingerprint, steps, channels = 'train', 'synthetic-b3', 2, 5

    def __init__(self, secondary_events=64):
        self.val_ids = np.arange(1023, 0, -2, dtype=np.int64)
        self.inputs = torch.zeros(2, 1024, 5)
        self.targets = torch.zeros(1024, dtype=torch.long)
        self.requests = []
        for index, group in enumerate(np.array_split(self.val_ids, 4)):
            self.inputs[:, group.tolist(), index] = 1
            self.targets[group.tolist()] = int(index >= 2)
        # Sparse positive exposures in channel 1, plus final-step events that
        # should affect output spike rates but never the audit exposure counts.
        self.inputs[0, self.val_ids[:secondary_events].tolist(), 4] = 1
        self.inputs[1, self.val_ids.tolist(), 4] = 1
        self.targets[self.val_ids[256:263].tolist()] = 0  # Seven incorrect labels.

    def batch(self, ids, device):
        ids = ids.tolist()
        if not set(ids).issubset(self.val_ids):
            raise AssertionError('audit opened a non-validation sample')
        self.requests.extend(ids)
        return self.inputs[:, ids].to(device), self.targets[ids].to(device)


def _validation_model():
    config = RunConfig(CALIBRATED_VARIANT, 100, 4, batch_size=63, channels=5, hidden=2, classes=2)
    model = _Classifier(config, gate_calibration=([math.log(2) / 2, 0.2], [0.35, 0.4]))
    with torch.no_grad():
        model.input.weight.copy_(torch.tensor([[1., 2., -1., -2., 0.], [0., 0., 0., 0., 1.2]]))
        model.neuron.f.copy_(torch.tensor([-.125, .3]))
        model.neuron.d.copy_(torch.tensor([.875, -.2]))
        model.head.weight.copy_(torch.tensor([[1., 0.], [-1., 0.]]))
    return config, model


class AuditTest(unittest.TestCase):
    def test_reproduces_validation_of_loaded_best_model_with_actual_fp32_gate_and_beta(self):
        config, trained = _validation_model()
        cache = _ValidationCache()
        best = {key: value.clone() for key, value in trained.state_dict().items()}
        with torch.no_grad():
            trained.head.weight.neg_()  # Its final epoch is not the best epoch.
        with tempfile.TemporaryDirectory() as temporary:
            location = Path(temporary)
            torch.save({'schema_version': 1, 'status': 'complete', 'config': asdict(config),
                        'best_epoch': 1, 'best_model': best, 'model': trained.state_dict()}, location / 'latest.pt')
            model = load_best(location)
        evaluated, reason = _evaluate(model, cache, cache.val_ids, config.batch_size,
                                      torch.device('cpu'), lambda: None, spike_rates=True)
        self.assertIsNone(reason)
        cache.requests.clear()
        result = gate.audit(model, config, cache, 'cpu', lambda: None)
        self.assertEqual(cache.requests, cache.val_ids.tolist())
        self.assertTrue(result['passed'])
        self.assertEqual(result['correct'], 505)
        self.assertEqual(result['correct'] / result['count'], evaluated['accuracy'])
        self.assertEqual(result['spike_rates'], evaluated['spike_rates'])
        self.assertEqual(result['spike_counts'], {'positive': 1088, 'negative': 512, 'positions': 2048})
        self.assertEqual(result['abs_d']['channels'], [0.875, float(np.float32(.2))])

        positive, negative = (result['signs'][key] for key in ('positive', 'negative'))
        self.assertEqual(positive['passing_channels'], 1)
        self.assertEqual(positive['coverage'], .8)
        self.assertEqual(positive['pooled']['events'], 320)
        self.assertEqual(positive['pooled']['abs_d_event_weighted']['q10'], float(np.float32(.2)))
        self.assertEqual(negative['passing_channels'], 1)
        self.assertEqual(negative['coverage'], 1.)
        self.assertEqual(negative['pooled']['events'], 256)
        self.assertEqual(negative['pooled']['abs_d_event_weighted']['q10'], .875)
        self.assertIsNone(negative['channels'][1]['g']['q10'])
        self.assertEqual(positive['channels'][1]['events'], 64)
        self.assertFalse(positive['channels'][1]['meets_channel_criteria'])
        self.assertEqual(negative['pooled']['firing_rate'], .25)
        self.assertEqual(positive['channels'][0]['abs_residual'],
                         {'q10': 0., 'q50': .5, 'q90': 1., 'q90_minus_q10': 1.})

        with torch.no_grad():
            neuron = model.neuron
            g = ((torch.log1p(torch.tensor([0., 1.])) - neuron.gate_m[0]) / neuron.gate_h[0]).tanh()
            beta = (neuron.a[0] + neuron.f[0] + neuron.d[0] * g).sigmoid()
        for row in (positive, negative):
            channel = row['channels'][0]
            for name, values in (('g', g.tolist()), ('beta', beta.tolist())):
                distribution = channel[name]
                self.assertEqual((distribution['q10'], distribution['q90']), tuple(values))
                self.assertEqual(distribution['q90_minus_q10'], values[1] - values[0])
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_each_sign_must_pass_including_when_one_sign_is_absent(self):
        config, model = _validation_model()
        cache = _ValidationCache(secondary_events=65)
        result = gate.audit(model, config, cache, 'cpu', lambda: None)
        self.assertTrue(result['signs']['positive']['pooled']['meets_channel_criteria'])
        self.assertFalse(result['signs']['positive']['passed'])
        self.assertTrue(result['signs']['negative']['passed'])
        self.assertFalse(result['passed'])
        cache = _ValidationCache()
        cache.val_ids = cache.val_ids[:256]
        result = gate.audit(model, config, cache, 'cpu', lambda: None)
        self.assertTrue(result['signs']['positive']['passed'])
        self.assertFalse(result['signs']['negative']['passed'])
        self.assertIsNone(result['signs']['negative']['coverage'])
        self.assertFalse(result['passed'])

    def test_audit_does_not_screen_on_beta_or_correct_count_and_supports_stop(self):
        config, model = _validation_model()
        cache = _ValidationCache()
        self.assertIsNone(gate.audit(model, config, cache, 'cpu', lambda: bool(cache.requests)))
        self.assertEqual(len(cache.requests), config.batch_size)
        with torch.no_grad():
            model.neuron.d.zero_()
            model.head.weight.neg_()
        result = gate.audit(model, config, cache, 'cpu', lambda: None)
        self.assertEqual(result['correct'], 7)
        self.assertTrue(result['passed'])
        self.assertEqual(result['signs']['positive']['channels'][0]['beta']['q90_minus_q10'], 0.)

    def test_freezes_inclusive_min_count_spread_and_saturation_thresholds(self):
        exact_spread = np.column_stack((np.repeat(np.array([-.25, .25], np.float32), 64),
                                        np.zeros((128, 2), dtype=np.float32)))
        self.assertFalse(gate._audit_metrics(exact_spread[1:], 128)['meets_channel_criteria'])
        self.assertTrue(gate._audit_metrics(exact_spread, 128)['meets_channel_criteria'])
        saturated = np.full((26, 3), 0.96, dtype=np.float32)
        exact_saturation = np.concatenate((exact_spread[:104], saturated))
        self.assertEqual(gate._audit_metrics(exact_saturation, 130)['fraction_saturated'], .2)
        self.assertTrue(gate._audit_metrics(exact_saturation, 130)['meets_channel_criteria'])
        exact_saturation[0] = saturated[0]
        self.assertFalse(gate._audit_metrics(exact_saturation, 130)['meets_channel_criteria'])

    def test_calibration_and_audit_reject_test_cache(self):
        config, model = _validation_model()
        cache = _ValidationCache()
        cache.kind = 'test'
        with self.assertRaisesRegex(ValueError, 'training cache'):
            gate.calibrate('unused', cache, 'cpu', lambda: None)
        with self.assertRaisesRegex(ValueError, 'train'):
            gate.audit(model, config, cache, 'cpu', lambda: None)
        self.assertEqual(cache.requests, [])


if __name__ == '__main__':
    unittest.main()
