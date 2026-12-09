"""Actual PA0 fitted-side, pause/resume, and separately authorized synthetic scoring."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from polarenc import runner

from polarattn import eval_fixture
from polarattn.fixture_train import cell_directory, certify_training, load_plan, run_training
from polarattn.scoring import score, verify_scores

ROOT = Path(__file__).resolve().parents[2]


class WorkflowAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = runner.configure_device('cpu')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='pa0-tests-')
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def _local(self, directory, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_training(directory, self.device, **kwargs)

    def _cli(self, command, directory, *tail):
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join(str(ROOT / p) for p in ('PolarAttention', 'PolarEncoder'))
        proc = subprocess.run([sys.executable, '-B', '-m', 'polarattn.pa0', command,
                               '--directory', str(directory), *tail], cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8',
                              errors='replace', timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        return proc.stdout

    def _same(self, expected, actual):
        if isinstance(expected, torch.Tensor):
            self.assertIsInstance(actual, torch.Tensor)
            self.assertEqual(expected.dtype, actual.dtype)
            self.assertTrue(torch.equal(expected, actual))
        elif isinstance(expected, dict):
            self.assertEqual(expected.keys(), actual.keys())
            for k, v in expected.items():
                self._same(v, actual[k])
        elif isinstance(expected, (tuple, list)):
            self.assertEqual(len(expected), len(actual))
            for left, right in zip(expected, actual, strict=True):
                self._same(left, right)
        else:
            self.assertEqual(expected, actual)

    def _same_records(self, a, b, *, first_only=False):
        plan, seal_a = certify_training(a, self.device)
        other, seal_b = certify_training(b, self.device)
        self.assertEqual(plan, other)
        self.assertEqual(len(seal_a['checkpoints']), 18)
        self.assertEqual(len(seal_b['checkpoints']), 18)
        for cell in plan['cells'][:1] if first_only else plan['cells']:
            ac, bc = (runner.read_checkpoint(cell_directory(path, cell), cell['identity'], complete=True)
                      for path in (a, b))
            skip = {'active_seconds', 'epoch_seconds', 'history'}
            self._same({k: v for k, v in ac.items() if k not in skip},
                       {k: v for k, v in bc.items() if k not in skip})
            self._same([{k: v for k, v in e.items() if k != 'elapsed_seconds'} for e in ac['history']],
                       [{k: v for k, v in e.items() if k != 'elapsed_seconds'} for e in bc['history']])
            self._same(runner.read_json(cell_directory(a, cell) / 'audit.json')['stats'],
                       runner.read_json(cell_directory(b, cell) / 'audit.json')['stats'])

    def test_first_update_independent_resume_and_scoring(self):
        original, restarted = (self.base / name for name in ('original', 'restarted'))
        with patch.object(eval_fixture, '_raw_rows', side_effect=AssertionError('held-out access')) as sentinel:
            self.assertEqual(self._local(original), 'complete')
            self.assertEqual(self._local(restarted, max_new_steps_per_cell=1), 'paused')
            plan = load_plan(restarted, self.device)
            self.assertEqual(plan['edges']['calibration_ids'], [104, 105, 106, 107])
            for order in plan['edges']['update_epochs']:
                self.assertEqual([sorted(epoch[0]) for epoch in order['epochs']], [[101, 102, 103]] * 2)
            first = plan['cells'][0]
            progress = runner.read_checkpoint(cell_directory(restarted, first), first['identity'])
            self.assertEqual(progress['completed_steps'], 1)
            self.assertFalse(progress['complete'])
            with self.assertRaises(ValueError):
                score(restarted, self.device, approve_plan=plan['plan_id'])
            with self.assertRaises(ValueError):
                score(original, self.device, approve_plan=None)
            with self.assertRaises(ValueError):
                score(original, self.device, approve_plan='0' * 64)
            sentinel.assert_not_called()
        self.assertIn('training: complete', self._cli('train', restarted, '--resume'))
        self._same_records(original, restarted)

        self.assertEqual(score(restarted, self.device, approve_plan=plan['plan_id'], max_new_cells=1), 'paused')
        output_path = restarted / 'evaluation' / 'summary.json'
        self.assertFalse(output_path.exists())
        with self.assertRaises(ValueError):
            verify_scores(restarted, self.device)
        unit_path = restarted / 'evaluation' / 'units' / str(first['seed']) / f"{first['arm']}.json"
        original_score = unit_path.read_bytes()
        self.assertIn('evaluation: complete', self._cli('score', restarted, '--approve-plan', plan['plan_id']))
        self.assertEqual(original_score, unit_path.read_bytes())
        with patch.object(eval_fixture, '_raw_rows', side_effect=AssertionError('verify opened panel')):
            report = verify_scores(restarted, self.device)
        self.assertEqual((report['n_units'], report['n_model_states']), (18, 36))
        self.assertTrue(report['synthetic_only'])
        for state, counts in report['counts'].items():
            self.assertEqual(sum(len(v) for v in counts.values()), 18, state)
            self.assertTrue(all(unit['n'] == 5 for v in counts.values() for unit in v.values()))

        damaged = json.loads(original_score)
        damaged['states']['last'][0]['pred'] = 1 - damaged['states']['last'][0]['pred']
        runner.atomic_json(unit_path, damaged)
        with self.assertRaisesRegex(ValueError, 'checksum'):
            verify_scores(restarted, self.device)
        unit_path.write_bytes(original_score)
        damaged['states']['last'][1]['id'] = damaged['states']['last'][0]['id']
        # Even with a freshly computed checksum, an invalid ordered sample record is refused.
        from polarattn.scoring import _digest
        damaged['score_sha256'] = _digest({k: v for k, v in damaged.items() if k != 'score_sha256'})
        runner.atomic_json(unit_path, damaged)
        with self.assertRaisesRegex(ValueError, 'strictly increasing'):
            verify_scores(restarted, self.device)
        unit_path.write_bytes(original_score)
        damaged = json.loads(original_score)
        damaged['states']['last'].reverse()
        damaged['score_sha256'] = _digest({k: v for k, v in damaged.items() if k != 'score_sha256'})
        runner.atomic_json(unit_path, damaged)
        with self.assertRaisesRegex(ValueError, 'strictly increasing'):
            verify_scores(restarted, self.device)

    def test_validation_interrupt_restarts_complete_validation(self):
        original, interrupted = (self.base / name for name in ('original', 'interrupted'))
        self.assertEqual(self._local(original), 'complete')
        real_validation = runner.validation
        stop = runner.Stop()
        calls = 0

        def interrupt(model, split, batch_size, device, should_stop):
            def guard():
                nonlocal calls
                calls += 1
                if calls == 2:
                    stop()
                return should_stop()
            return real_validation(model, split, batch_size, device, guard)

        with patch.object(runner, 'validation', side_effect=interrupt):
            self.assertEqual(self._local(interrupted, stop=stop), 'paused')
        self.assertEqual(calls, 2)
        plan = load_plan(interrupted, self.device)
        first = plan['cells'][0]
        progress = runner.read_checkpoint(cell_directory(interrupted, first), first['identity'])
        self.assertEqual((progress['epoch'], progress['next_batch'], progress['completed_steps']), (0, 1, 1))
        self.assertEqual(progress['history'], [])
        self.assertIsNone(progress['best'])
        self.assertEqual(self._local(interrupted, resume=True), 'complete')
        self._same_records(original, interrupted, first_only=True)

    def test_manifest_checkpoint_and_audit_faults_fail_before_open(self):
        directory = self.base / 'tamper'
        self.assertEqual(self._local(directory), 'complete')
        plan = load_plan(directory, self.device)
        first = plan['cells'][0]
        manifest = directory / 'plan.json'
        checkpoint = cell_directory(directory, first) / 'resume.pt'
        audit = cell_directory(directory, first) / 'audit.json'
        with patch.object(eval_fixture, '_raw_rows', side_effect=AssertionError('held-out access')) as sentinel:
            for path in (manifest, checkpoint, audit):
                with self.subTest(path=path.name):
                    original = path.read_bytes()
                    if path == manifest:
                        for key, value in [('seeds', [702, 703]), ('budget', {}), ('device', {})]:
                            runner.atomic_json(path, {**plan, key: value})
                            with self.assertRaises(ValueError):
                                self._local(directory, resume=True)
                            with self.assertRaises(ValueError):
                                score(directory, self.device, approve_plan=plan['plan_id'])
                    else:
                        path.write_bytes(original + b'\x00')
                        with self.assertRaisesRegex(ValueError, 'SHA-256'):
                            score(directory, self.device, approve_plan=plan['plan_id'])
                    path.write_bytes(original)
            sentinel.assert_not_called()
        self.assertEqual(certify_training(directory, self.device)[0], plan)

    def test_atomic_write_failure_lock_and_no_overwrite(self):
        directory = self.base / 'writers'
        self.assertEqual(self._local(directory, max_new_steps_per_cell=1), 'paused')
        plan = load_plan(directory, self.device)
        first = plan['cells'][0]
        checkpoint = cell_directory(directory, first) / 'resume.pt'
        old = checkpoint.read_bytes()

        def fail_write(out):
            out.write(b'incomplete')
            raise OSError('simulated write failure')

        with self.assertRaises(OSError):
            runner.atomic_file(checkpoint, fail_write)
        self.assertEqual(checkpoint.read_bytes(), old)
        self.assertFalse(list(checkpoint.parent.glob('*.tmp')))
        with runner.single_writer(directory), self.assertRaises(RuntimeError):
            self._local(directory, resume=True)
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            self._local(directory)
        self.assertEqual(checkpoint.read_bytes(), old)


if __name__ == '__main__':
    unittest.main()
