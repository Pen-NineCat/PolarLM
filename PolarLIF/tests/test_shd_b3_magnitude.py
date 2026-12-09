"""Synthetic checks for calibrated retention, pairing, and stage isolation."""

from argparse import Namespace
from dataclasses import replace
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from ptc_lif.neuron import PTCLIF
from ptc_lif.shd import _write_json
from ptc_lif.shd_b3_freeze import sha256, verify_freeze
from ptc_lif.shd_b3_magnitude import VARIANT, _calibration, _decision, _paired, _test
from ptc_lif.shd_train import RunConfig, _Classifier, _load, load_best, run_training
import test_shd_train
from test_shd_train import TinyCache


class TestB3CalibratedModel(unittest.TestCase):
    def test_paired_initialization_and_storage(self):
        config = RunConfig(VARIANT, 100, 4)
        calibration = (torch.full((128,), 0.75, requires_grad=True), torch.full((128,), 0.4))
        trial = _Classifier(config, gate_calibration=calibration)
        polarity = _Classifier(replace(config, variant='polarity'))
        for key, weight in polarity.state_dict().items():
            torch.testing.assert_close(trial.state_dict()[key], weight, atol=0, rtol=0)
        params = list(trial.parameters())
        buffers = dict(trial.named_buffers())
        self.assertEqual(sum(x.numel() for x in params), 92564)
        self.assertEqual(set(buffers), {'neuron.gate_m', 'neuron.gate_h'})
        self.assertEqual(sum(x.numel() * x.element_size() for x in buffers.values()), 1024)
        self.assertTrue(all(x.dtype == torch.float32 and not x.requires_grad for x in buffers.values()))
        with torch.no_grad():
            calibration[0].zero_()
        self.assertEqual(trial.neuron.gate_m[0].item(), 0.75)
        with self.assertRaisesRegex(ValueError, 'invalid per-channel'):
            PTCLIF(1, VARIANT, gate_calibration=([0.5], [0.125]))
        with self.assertRaisesRegex(ValueError, 'required only'):
            PTCLIF(1, VARIANT)

    def test_stepwise_reduction_and_mirror(self):
        currents = torch.tensor([[1.1, -1.3], [-0.7, 0.34], [1.5, 0.2], [0.0, 0.0], [-1.0, 1.0]])
        trial = PTCLIF(2, VARIANT, gate_calibration=([0.8, 0.4], [0.5, 0.25]))
        shared = PTCLIF(2, 'shared')
        event = PTCLIF(2, 'event')
        for actual, expected in zip(trial(currents), shared(currents)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        with torch.no_grad():
            event.f.copy_(torch.tensor([-0.4, 1.2]))
            trial.f.copy_(event.f)
        for actual, expected in zip(trial(currents), event(currents)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        with torch.no_grad():
            trial.d.copy_(torch.tensor([-1.4, 4.2]))
        for actual, expected in zip(trial(currents), trial(-currents)):
            torch.testing.assert_close(actual, -expected, atol=0, rtol=0)

    def test_hand_step_and_detached_gate_derivatives(self):
        trial = PTCLIF(1, VARIANT, gate_calibration=([0.5], [0.25])).double()
        with torch.no_grad():
            trial.a.fill_(0.2)
            trial.f.fill_(-0.1)
            trial.d.fill_(0.6)
        # First spike lies inside the surrogate support, so a missing detach
        # in the event or reset inputs would also change dU[1]/dI[0].
        currents = torch.tensor([[1.25], [0.3]], dtype=torch.float64, requires_grad=True)
        g = math.tanh((math.log1p(0.25) - 0.5) / 0.25)
        beta = 1 / (1 + math.exp(-(0.1 + 0.6 * g)))
        trace = trial(currents)
        self.assertEqual(trace.spikes[0].item(), 1)
        self.assertAlmostEqual(trace.pre_reset[1].item(), beta * 0.25 + 0.3)
        grad_x, grad_a, grad_f, grad_d = torch.autograd.grad(
            trace.pre_reset[1].sum(), (currents, trial.a, trial.f, trial.d))
        self.assertAlmostEqual(grad_x[0].item(), beta)
        self.assertAlmostEqual(grad_x[1].item(), 1)
        self.assertAlmostEqual(grad_a.item(), 0.25 * beta * (1 - beta))
        self.assertAlmostEqual(grad_f.item(), grad_a.item())
        self.assertAlmostEqual(grad_d.item(), grad_a.item() * g)
        self.assertFalse(trial._calibrated_gate(currents).requires_grad)

    def test_resume_equivalence_and_hash_rejection(self):
        config = RunConfig(VARIANT, 103, 4, epochs=2, batch_size=2, channels=3, hidden=3, classes=2)
        trial = dict(device='cpu', gate_calibration=([0.25, 0.5, 0.75], [0.25, 0.3, 0.4]),
                     run_binding='a' * 64)
        with tempfile.TemporaryDirectory() as work:
            full, resumed = Path(work) / 'full', Path(work) / 'resumed'
            reference = run_training(config, cache=TinyCache(), run_dir=full, **trial)
            partial = TinyCache()
            paused = run_training(config, cache=partial, run_dir=resumed,
                                  should_stop=lambda: 'synthetic stop' if partial.train_batches else None,
                                  **trial)
            self.assertEqual((paused['status'], paused['global_step']), ('paused', 1))
            ckpt = resumed / 'latest.pt'
            digest = sha256(ckpt)
            with self.assertRaisesRegex(ValueError, 'binding does not match'):
                run_training(config, cache=TinyCache(), run_dir=resumed,
                             **{**trial, 'run_binding': 'b' * 64})
            with self.assertRaisesRegex(ValueError, 'buffers do not match'):
                run_training(config, cache=TinyCache(), run_dir=resumed,
                             **{**trial, 'gate_calibration': ([0.5] * 3, [0.25] * 3)})
            self.assertEqual(sha256(ckpt), digest)
            actual = run_training(config, cache=TinyCache(), run_dir=resumed, **trial)
            self.assertEqual(actual, reference)
            expected_state = _load(full / 'latest.pt')
            actual_state = _load(ckpt)
            checker = test_shd_train.TestSHDTraining()
            checker.assert_tree_equal(actual_state, expected_state)
            model = load_best(resumed)
            torch.testing.assert_close(model.neuron.gate_m, torch.tensor(trial['gate_calibration'][0]))


class TestB3StageGuards(unittest.TestCase):
    def test_test_cache_not_opened_before_formal_audits(self):
        configs = [RunConfig(VARIANT, seed, 4) for seed in range(10)]
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            args = Namespace(cache=out / 'not-opened-test.npz')
            with (patch('ptc_lif.shd_data.load_cache') as load,
                  patch('ptc_lif.shd_b3_magnitude._audit_record', side_effect=ValueError('missing audit'))):
                with self.assertRaisesRegex(ValueError, 'missing audit'):
                    _test(out, args, configs, {}, None, 'binding', 'cpu', lambda: None)
                load.assert_not_called()
            with (patch('ptc_lif.shd_data.load_cache') as load,
                  patch('ptc_lif.shd_b3_magnitude._audit_record', return_value={'passed': True})):
                with self.assertRaisesRegex(ValueError, 'formal-complete'):
                    _test(out, args, configs, {}, None, 'binding', 'cpu', lambda: None)
                load.assert_not_called()

    def test_wrong_training_cache_path_rejected_without_opening_it(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'freeze.json'
            _write_json(path, {'schema': 1, 'code': {}, 'train_cache': {'path': 'data/shd_train.npz'}})
            with (patch('ptc_lif.shd_b3_freeze._require'), patch('ptc_lif.shd_b3_freeze.sha256') as digest):
                with self.assertRaisesRegex(ValueError, 'train cache does not match'):
                    verify_freeze(path, stage='magnitude', cache=Path('would-be-official-test.npz'))
                digest.assert_not_called()

    def test_changed_calibration_rejected_before_resume(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            _write_json(out / 'recipe.json', {})
            _write_json(out / 'calibration.json', {'h': [0.25]})
            _write_json(out / 'calibration-complete.json', {'recipe_sha256': sha256(out / 'recipe.json'),
                        'sha256': sha256(out / 'calibration.json')})
            _write_json(out / 'calibration.json', {'h': [0.5]})
            with self.assertRaisesRegex(ValueError, 'calibration-complete'):
                _calibration(out, {}, {})

    def test_practical_band_and_failed_formal_seed(self):
        self.assertEqual(_decision(_paired([0.6] * 10), True), 'polarity_advantage_over_this_control')
        self.assertEqual(_decision(_paired([-0.6] * 10), True), 'calibrated_control_advantage')
        self.assertEqual(_decision(_paired([0.1] * 10), True), 'difference_within_practical_equivalence_band')
        self.assertEqual(_decision(_paired([0.1] * 10), False), 'exposure_not_established_for_all_seeds')
        self.assertEqual(_decision({'mean': 0.0, 'ci95': [-0.5, 0.5]}, True),
                         'no_practical_advantage_or_equivalence_established')


if __name__ == '__main__':
    unittest.main()
