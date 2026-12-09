"""Synthetic PA2 lifecycle: actual shared runner, protected budget and certified cells."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
from polarenc import runner

from polarattn import formal
from polarattn.fixture_train import FixtureJob
from polarattn.fixtures import fit_fixture
from polarattn.formal_state import ActiveBudget, binding, cell_directory, known_certificate, publish, validate_record


class FormalWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = runner.configure_device('cpu')

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='pa2-workflow-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = fit_fixture()
        self.job = FixtureJob(700, 'signed', 'pow2_l1')
        self.cell = {'seed': 700, 'qk_mode': 'signed', 'mapping': 'pow2_l1', 'arm': 'signed-pow2_l1', 'identity': 'fixture-cell'}
        count = sum(p.numel() for p in self.job.model(self.data.vocab_size).parameters())
        self.plan = {'kind': 'fixture-only', 'plan_id': 'fixture-plan', 'cells': [self.cell],
                     'recipe': {'epochs': 2, 'steps': 2, 'heads': 2, 'batch_size': 4}, 'checkpoint_every': 1,
                     'fit': {'tensors': {'train': {'ids': {'shape': [3]}}}}, 'valid_n': len(self.data.valid.ids),
                     'initialization': {'discrete_parameters': count}, 'active_budget_seconds': 3600,
                     'expected_steps': 2, 'pilot': {'audit_reserve_seconds': {self.cell['arm']: 0.01}}}
        self.stop = runner.Stop()

    def _budget(self, directory, *, fresh=True, **kwargs):
        directory.mkdir(exist_ok=True)
        return ActiveBudget(directory, self.plan, started=time.monotonic(), wall_started=time.time(), fresh=fresh, **kwargs)

    def _run_cell(self, directory, budget):
        with contextlib.redirect_stdout(io.StringIO()), patch.object(formal, 'FormalJob', FixtureJob):
            return formal._train_cell(directory, self.cell, self.plan, self.data, self.device, self.stop, budget, 1)

    def test_certifies_real_runner_and_protects_resume_bytes(self):
        normal, restarted = self.root / 'normal', self.root / 'restarted'
        budget = self._budget(normal)
        first, first_audit = self._run_cell(normal, budget)
        budget.commit(close=True)
        original_train = runner.train
        budget = self._budget(restarted)

        def one_step(*args, **kwargs):
            return original_train(*args, **kwargs, max_new_steps=1)

        with patch.object(runner, 'train', side_effect=one_step):
            self.assertIsNone(self._run_cell(restarted, budget))
        partial_path = cell_directory(restarted, self.cell)
        partial = runner.read_checkpoint(partial_path, self.cell['identity'])
        self.assertEqual(partial['completed_steps'], 1)
        self.assertFalse((partial_path / 'certificate.json').exists())
        budget.commit(close=True)
        self.assertIsNone(binding(restarted / 'budget.json')['active_wall_anchor'])
        budget = self._budget(restarted, fresh=False)
        last, last_audit = self._run_cell(restarted, budget)
        budget.commit(close=True)
        self.assertEqual(last_audit, first_audit)
        stable = ['n', 'correct', 'best_epoch', 'validation_history_sha256', 'completed_steps']
        self.assertEqual({k: last[k] for k in stable}, {k: first[k] for k in stable})
        a, b = (runner.read_checkpoint(cell_directory(d, self.cell), self.cell['identity'], complete=True)
                for d in (normal, restarted))
        for model in ('model', 'best'):
            a_weights = a[model] if model == 'model' else a[model]['model']
            b_weights = b[model] if model == 'model' else b[model]['model']
            self.assertTrue(all(torch.equal(v, b_weights[k]) for k, v in a_weights.items()))
        with patch.object(runner, 'read_checkpoint', side_effect=AssertionError('should rehash, not load')):
            self.assertEqual(known_certificate(partial_path, self.cell), (last, last_audit))
        path = partial_path / 'resume.pt'
        with path.open('ab') as handle:
            handle.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'checkpoint bytes changed'):
            known_certificate(partial_path, self.cell)

    def test_wrong_approval_and_missing_data_do_not_start_training(self):
        out = self.root / 'prepared'
        out.mkdir()
        runner.atomic_json(out / 'plan.json', self.plan)
        publish(out / 'preflight.json', {'plan_id': self.plan['plan_id'], 'disk_free_bytes': 42, 'cuda_free_bytes': None})
        formal._publish_status(out, self.plan, 'prepared')
        args = (self.root / 'not-opened', self.root / 'no-pilot', self.root / 'no-timing', out, self.device)
        with patch.object(formal, 'validate_plan_identity'), patch.object(formal, '_build') as build:
            with self.assertRaisesRegex(ValueError, 'approval'):
                formal.train_run(*args, approve_plan='different')
            with self.assertRaisesRegex(ValueError, '--resume'):
                formal.train_run(*args, approve_plan=self.plan['plan_id'], resume=True)
            build.assert_not_called()
        self.assertFalse((out / 'budget.json').exists())
        self.assertFalse((out / 'cells').exists())

    def test_budget_hard_stop_debt_and_session_limits(self):
        payload = {'plan_id': self.plan['plan_id'], 'charged_seconds': 100., 'limit_seconds': 3600, 'active_wall_anchor': 1000.}
        publish(self.root / 'budget.json', payload)
        with patch('polarattn.formal_state.time.monotonic', return_value=110.), patch('polarattn.formal_state.time.time', return_value=1050.):
            clock = ActiveBudget(self.root, self.plan, started=100., wall_started=1040., fresh=False, session_seconds=20.)
            self.assertEqual(clock.used(), 150.)
            self.assertEqual(clock.remaining(), 10.)
            self.assertEqual(clock.global_deadline, 3560.)
            self.assertEqual(clock.stop_status(), 'paused')
        with self.assertRaisesRegex(ValueError, 'reset'):
            ActiveBudget(self.root, self.plan, started=100., wall_started=1040., fresh=True)
        with self.assertRaisesRegex(ValueError, 'hard stop'):
            ActiveBudget(self.root, self.plan, started=100., wall_started=1010., fresh=False)

    def test_best_earliest_rule_and_missing_state(self):
        directory = self.root / 'validation'
        self._run_cell(directory, self._budget(directory))
        record = runner.read_checkpoint(cell_directory(directory, self.cell), self.cell['identity'], complete=True)
        self.assertIsNone(validate_record(record, self.cell, self.plan, job=self.job, vocab_size=self.data.vocab_size, complete=True))
        record['best']['epoch'] = 1 if record['best']['epoch'] == 2 else 2
        with self.assertRaisesRegex(ValueError, 'earliest-highest'):
            validate_record(record, self.cell, self.plan, job=self.job, vocab_size=self.data.vocab_size, complete=True)
        record.pop('optimizer')
        with self.assertRaisesRegex(ValueError, 'resumable state'):
            validate_record(record, self.cell, self.plan, job=self.job, vocab_size=self.data.vocab_size, complete=True)


if __name__ == '__main__':
    unittest.main()
