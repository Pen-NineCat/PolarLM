"""Exercise the separate magnitude queue with small synthetic train and test caches."""

from dataclasses import asdict, replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from ptc_lif import shd, shd_magnitude as control
from ptc_lif.shd_data import build_cache
from ptc_lif.shd_train import RunConfig, _Classifier, _load


class MagnitudeQueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.b1 = Path(temp.name) / 'b1'
        self.out = Path(temp.name) / 'magnitude'
        samples = [([0.05] * 20, list(range(i, i + 20))) for i in range(8)]
        self.train = build_cache(samples, [0, 1] * 4, kind='train')
        self.test = build_cache(samples[:4], [0, 1] * 2, kind='test')
        self.template = RunConfig('polarity', 0, 4, epochs=1, batch_size=4, hidden=3, classes=2)
        self.plan = [asdict(replace(self.template, variant=v, seed=s))
                     for s in range(10) for v in ('shared', 'event', 'polarity')]
        shd._write_json(self.b1 / 'formal-plan.json', self.plan)
        shd._write_json(self.b1 / 'formal-complete.json', {'runs': 30, 'selected_gain': 4})
        shd._write_json(self.b1 / 'training-data.json', {'schema': 1, 'device': 'cpu',
                        'train_fingerprint': self.train.fingerprint})
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())

    def args(self, command):
        return SimpleNamespace(command=command, b1=self.b1, out=self.out, cache=Path('synthetic'),
                               device='cpu', checkpoint_every=1)

    def run_command(self, args, cache, stop=lambda: None):
        with patch('ptc_lif.shd_data.load_cache', return_value=cache):
            return control._command(args, stop)

    def test_checkpoint_resume_read_only_b1_and_paired_evaluation(self):
        shd._write_json(self.b1 / 'test-set.json', {'test_fingerprint': self.test.fingerprint})
        shd._write_json(self.b1 / 'test-summary.json', {
            'per_seed_accuracy_percent': {str(s): {'polarity': 75} for s in range(10)}})
        for seed in range(10):
            run = shd._run_dir(self.b1, 'formal', replace(self.template, seed=seed))
            shd._write_json(run / 'test.json', {'status': 'complete', 'accuracy': 0.75, 'count': 4})
        snapshot = {p: p.read_bytes() for p in self.b1.rglob('*.json')}

        with patch('ptc_lif.shd_data.load_cache') as load:
            with self.assertRaisesRegex(ValueError, 'before opening'):
                control._command(self.args('test'), lambda: None)
            load.assert_not_called()

        expected = replace(self.template, variant='magnitude')
        location = shd._run_dir(self.out, 'formal', expected) / 'latest.pt'
        paused = lambda: 'stop' if location.exists() and _load(location)['next_batch'] == 1 else None
        self.assertFalse(self.run_command(self.args('run'), self.train, paused))
        self.assertEqual(_load(location)['status'], 'paused')
        self.assertFalse((self.out / 'magnitude-complete.json').exists())
        self.assertTrue(self.run_command(self.args('run'), self.train))
        self.assertEqual(_load(location)['global_step'], 2)
        self.assertTrue(self.run_command(self.args('audit'), self.train))
        audit = shd._read_json(self.out / 'validation-gate.json')
        self.assertEqual([r['seed'] for r in audit['records']], list(range(10)))

        other = build_cache([([], [])], [0], kind='test')
        with self.assertRaisesRegex(ValueError, 'fingerprint differs'):
            self.run_command(self.args('test'), other)
        self.assertTrue(self.run_command(self.args('test'), self.test))
        self.assertTrue(self.run_command(self.args('test'), self.test))
        results = shd._read_json(self.out / 'test-summary.json')
        self.assertEqual(results['test_count'], 4)
        self.assertEqual(len(results['per_seed']), 10)
        self.assertEqual(results['mean_accuracy_percent']['polarity'], 75)
        self.assertEqual({p: p.read_bytes() for p in self.b1.rglob('*.json')}, snapshot)

    def test_plan_copies_all_settings_and_rejects_unpaired_changes(self):
        configs, plan = control._plan(self.b1)
        self.assertEqual(configs, [replace(self.template, variant='magnitude', seed=s) for s in range(10)])
        self.assertEqual(plan['training_data']['train_fingerprint'], self.train.fingerprint)
        p = _Classifier(self.template)
        m = _Classifier(configs[0])
        self.assertEqual(p.state_dict().keys(), m.state_dict().keys())
        for name, tensor in p.state_dict().items():
            torch.testing.assert_close(tensor, m.state_dict()[name], rtol=0, atol=0)
        self.plan[0]['lr'] *= 2
        shd._write_json(self.b1 / 'formal-plan.json', self.plan)
        with self.assertRaisesRegex(ValueError, 'paired runs'):
            control._plan(self.b1)

    def test_rejects_path_overlapping_baseline_and_wrong_train_fingerprint(self):
        args = self.args('run')
        args.out = self.b1 / 'inside'
        with self.assertRaisesRegex(ValueError, 'nonoverlapping'):
            self.run_command(args, self.train)
        self.assertFalse(args.out.exists())
        other = build_cache([([], []), ([], [])], [0, 0], kind='train')
        with self.assertRaisesRegex(ValueError, 'same train/validation cache'):
            self.run_command(self.args('run'), other)
        self.assertFalse((self.out / 'magnitude-plan.json').exists())


if __name__ == '__main__':
    unittest.main()
