"""SST-2 pilot orchestration tests with a small synthetic fitting fixture only."""

from __future__ import annotations

import contextlib
from dataclasses import replace
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from polarenc import runner

from polarattn import pilot
from polarattn.fixtures import ARMS, fit_fixture
from polarattn.pilot_protocol import DOSES, PILOT_SECONDS, VERSION, data_binding, digest, fitting_data


class PilotWorkflow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='pa1-tests-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.device = runner.configure_device('cpu')
        # Within pilot, calibration is a subset of train (unlike the PA0 stub).
        fixture = fit_fixture()
        self.data = replace(fixture, calibration=fixture.train, metadata={**fixture.metadata, 'internal_train': {'rows': 60}})
        self.timing = self.root / 'timing'
        self.pilot_dir = self.root / 'pilot'
        self.source = self.root / 'train.tsv'
        self.fake_runtime = {'protocol': VERSION, 'test': 'synthetic-only'}
        self.fake_init = {'by_seed': {'100': {}, '101': {}}, 'discrete_parameters': 200}
        self.cost = {'status': 'complete', 'estimate': {'pilot_estimated_seconds': 100.0,
                     'formal_estimated_seconds': 1000.0,
                     'arm_seconds': {f'{m}-{g}': {'audit_seconds': 10.0} for m, g in ARMS}}}

    def _patch(self, *names):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        values = {'runtime_binding': self.fake_runtime, 'fitting_data': self.data,
                  'initialization_binding': self.fake_init, 'profile': self.cost}
        result = [stack.enter_context(patch.object(pilot, name, return_value=values[name])) for name in names]
        # Keep test runner output short and avoid recording any synthetic score as evidence.
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        return result

    def _time(self):
        return pilot.run_timing(self.source, self.timing, self.device)

    def _run(self, **kwargs):
        return pilot.run_pilot(self.source, self.timing, self.pilot_dir, self.device, **kwargs)

    def test_only_explicit_train_member_can_reach_parser(self):
        with patch('polarattn.pilot_protocol.prepare') as stub:
            for name in ('dev.tsv', 'test.tsv', 'SST-2.zip', 'TRAIN.tsv'):
                with self.assertRaisesRegex(ValueError, 'official train.tsv'):
                    fitting_data(self.root / name)
            stub.assert_not_called()
        with patch('polarattn.pilot_protocol.prepare', return_value=Mock(metadata={'source': {'raw_sha256': 'other'}})):
            with self.assertRaisesRegex(ValueError, 'original official train.tsv bytes'):
                fitting_data(self.source)
        with self.assertRaises(ValueError):
            data_binding(fit_fixture())

    def test_full_doses_only_and_first_passing_dose(self):
        self._patch('runtime_binding', 'fitting_data', 'initialization_binding', 'profile')
        self.assertTrue(self._time()['pilot_eligible'])
        evaluated, visited = [], []

        def complete_cell(path, cell, *args):
            visited.append(cell)
            return {**cell, 'checkpoint_sha256': 'checkpoint', 'audit_sha256': 'audit', 'audit': {},
                    'params': 200, 'completed_steps': 4}

        def decide(rows, **kwargs):
            self.assertEqual(len(rows), 18)
            self.assertEqual(len({r['identity'] for r in visited[-18:]}), 18)
            self.assertEqual(len({(r['seed'], r['qk_mode'], r['mapping']) for r in rows}), 18)
            self.assertTrue(all(r.keys() == {'seed', 'qk_mode', 'mapping', 'params', 'completed_steps', 'audit'} for r in rows))
            dose, = {r['regularizer'] for r in visited[-18:]}
            evaluated.append(dose)
            return {'passed': dose == DOSES[1], 'failures': [] if dose == DOSES[1] else [{'gate': 'fixture'}]}

        with patch.object(pilot, '_cell_result', side_effect=complete_cell) as unit, \
                patch.object(pilot, 'evaluate_dose', side_effect=decide):
            outcome = self._run()
            self.assertEqual(outcome['selected_regularizer'], DOSES[1])
            self.assertEqual(outcome['status'], 'selected')
            self.assertEqual(evaluated, list(DOSES[:2]))
            self.assertEqual(unit.call_count, 36)
            self.assertFalse((self.pilot_dir / 'lambda-03').exists())
        with self.assertRaisesRegex(ValueError, 'not overwritten'):
            self._run()

    def test_bad_cost_and_changed_timing_prevent_training(self):
        _, _, _, probe = self._patch('runtime_binding', 'fitting_data', 'initialization_binding', 'profile')
        probe.return_value = {**self.cost, 'estimate': {**self.cost['estimate'], 'pilot_estimated_seconds': PILOT_SECONDS + 1}}
        report = self._time()
        self.assertFalse(report['pilot_eligible'])
        with patch.object(pilot, '_cell_result') as train:
            with self.assertRaisesRegex(ValueError, 'Do not start PA1'):
                self._run()
            path = self.timing / 'timing.json'
            runner.atomic_json(path, {**report, 'pilot_eligible': True})
            with self.assertRaisesRegex(ValueError, 'Invalid PA1 timing record'):
                self._run()
            train.assert_not_called()

    def test_pause_then_resume_with_same_plan(self):
        self._patch('runtime_binding', 'fitting_data', 'initialization_binding', 'profile')
        self._time()
        stop = runner.Stop()

        def request_pause(*_):
            stop()
            return None

        with patch.object(pilot, '_cell_result', side_effect=request_pause), patch.object(pilot, 'evaluate_dose') as gate:
            outcome = self._run(stop=stop)
            self.assertEqual(outcome['status'], 'paused')
            self.assertEqual(outcome['completed_doses'], [])
            gate.assert_not_called()
        ledger = runner.read_json(self.pilot_dir / 'budget.json')
        self.assertIsNone(ledger['active_wall_anchor'])
        plan_id = runner.read_json(self.pilot_dir / 'plan.json')['plan_id']
        with patch.object(pilot, '_cell_result', side_effect=lambda _, cell, *_args: {
            **cell, 'checkpoint_sha256': 'checkpoint', 'audit_sha256': 'audit', 'audit': {},
            'params': 200, 'completed_steps': 4}), \
                patch.object(pilot, 'evaluate_dose', return_value={'passed': True, 'failures': []}):
            outcome = self._run(resume=True)
            self.assertEqual(outcome['plan_id'], plan_id)
            self.assertEqual(outcome['selected_regularizer'], DOSES[0])
        newer = runner.read_json(self.pilot_dir / 'budget.json')
        self.assertGreater(newer['charged_seconds'], ledger['charged_seconds'])
        self.assertIsNone(newer['active_wall_anchor'])

    def test_hard_stop_recovers_without_resetting_remaining_budget(self):
        plan = {'plan_id': 'known', 'active_budget_seconds': 100}
        old = {'plan_id': 'known', 'limit_seconds': 100, 'charged_seconds': 40, 'active_wall_anchor': 1000}
        runner.atomic_json(self.root / 'budget.json', {**old, 'sha256': digest(old)})
        with patch.object(pilot.time, 'monotonic', return_value=30), patch.object(pilot.time, 'time', return_value=1016):
            clock = pilot._Budget(self.root, plan, 29, 1015, resume=True)
            self.assertEqual(clock.used(), 56)
            self.assertEqual(clock.remaining(), 44)
            self.assertEqual(clock.deadline, 74)
        with self.assertRaisesRegex(ValueError, 'hard-stop'):
            pilot._Budget(self.root, plan, 29, 1009, resume=True)


if __name__ == '__main__':
    unittest.main()
