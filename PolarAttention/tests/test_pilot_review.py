"""Read-only reproduction of a complete pilot decision from synthetic artifacts."""

from pathlib import Path
import tempfile
import unittest

from polarenc.runner import atomic_json, read_json

from polarattn.fixtures import arm_id
from polarattn.pilot_protocol import DOSES, SEEDS, VERSION, digest, file_sha256
from polarattn.pilot_review import review
from test_pilot_gate import (
    ARMS, DISCRETE_PARAMETERS, EXPECTED_STEPS, HEADS, STEPS, VALID_N, WIDTH, dose, evaluate,
)


def write_bound(path, payload, key='sha256'):
    atomic_json(path, {**payload, key: digest(payload)})
    return digest(payload)


class TestPilotReview(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='pa1-review-tests-')
        self.addCleanup(self.tmp.cleanup)
        self.timing = Path(self.tmp.name) / 'timing'
        self.pilot = Path(self.tmp.name) / 'pilot'
        sources = {'source_sha256': {}, 'environment_sha256': {}}
        fit = {'synthetic': True}
        timing = {'kind': VERSION + ':timing', 'runtime': sources, 'fit': fit, 'pilot_eligible': True}
        self.timing_id = write_bound(self.timing / 'timing.json', timing, 'timing_id')
        plain = []
        for regularizer in DOSES:
            for seed in SEEDS:
                for mode, mapping in ARMS:
                    plain.append({'regularizer': regularizer, 'seed': seed, 'qk_mode': mode,
                                  'mapping': mapping, 'arm': arm_id(mode, mapping)})
        unbound = {'kind': VERSION + ':pilot', 'runtime': sources, 'fit': fit, 'timing_id': self.timing_id,
                   'initialization': {'discrete_parameters': DISCRETE_PARAMETERS}, 'expected_steps': EXPECTED_STEPS,
                   'recipe': {'steps': STEPS, 'heads': HEADS, 'width': WIDTH}, 'valid_n': VALID_N,
                   'majority_correct': 50, 'cells': plain}
        self.plan_id = digest(unbound)
        self.cells = [{**cell, 'identity': digest({'plan_id': self.plan_id, **cell})} for cell in plain]
        atomic_json(self.pilot / 'plan.json', {**unbound, 'plan_id': self.plan_id, 'cells': self.cells})
        self._write_dose()

    def _write_dose(self):
        binding = []
        candidates = dose()
        for record, cell in zip(candidates, self.cells[:18], strict=True):
            path = self.pilot / 'lambda-01' / str(cell['seed']) / cell['arm']
            path.mkdir(parents=True)
            # Stub bytes prove that the reviewer hashes but never deserializes a model.
            checkpoint = path / 'resume.pt'
            checkpoint.write_bytes(b'not a checkpoint')
            checkpoint_sha = file_sha256(checkpoint)
            audit = path / 'audit.json'
            write_bound(audit, {**cell, **record, 'checkpoint_sha256': checkpoint_sha})
            binding.append({'seed': cell['seed'], 'arm': cell['arm'], 'identity': cell['identity'],
                            'checkpoint_sha256': checkpoint_sha, 'audit_sha256': file_sha256(audit)})
        gate_path = self.pilot / 'lambda-01' / 'gate.json'
        decision = evaluate(candidates)
        self.assertTrue(decision['passed'])
        write_bound(gate_path, {'plan_id': self.plan_id, 'regularizer': DOSES[0], 'result': decision,
                                'checkpoint_and_audit': binding})
        atomic_json(self.pilot / 'status.json', {'kind': VERSION + ':pilot', 'plan_id': self.plan_id,
                    'status': 'selected', 'active_seconds': 20.0, 'selected_regularizer': DOSES[0],
                    'completed_doses': [{'regularizer': DOSES[0], 'passed': True, 'cells': 18,
                                         'n_failures': 0, 'gate_sha256': file_sha256(gate_path)}]})

    def test_recomputes_complete_dose_without_loading_models(self):
        outcome = review(self.pilot, self.timing)
        self.assertEqual(outcome['timing_id'], self.timing_id)
        self.assertEqual(outcome['selected_regularizer'], DOSES[0])
        self.assertEqual(outcome['doses'][0]['cells'], 18)
        self.assertEqual(outcome['doses'][0]['event_rate_range'], [0.20, 0.20])
        self.assertEqual(len(outcome['doses'][0]['anchors']), 4)

    def test_checkpoint_or_wrong_first_passing_claim_is_refused(self):
        status_path = self.pilot / 'status.json'
        saved = read_json(status_path)
        atomic_json(status_path, {**saved, 'selected_regularizer': DOSES[1]})
        with self.assertRaisesRegex(ValueError, 'wrong first passing dose'):
            review(self.pilot, self.timing)
        atomic_json(status_path, saved)
        cell = self.cells[0]
        checkpoint = self.pilot / 'lambda-01' / str(cell['seed']) / cell['arm'] / 'resume.pt'
        checkpoint.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'dose binding changed'):
            review(self.pilot, self.timing)


if __name__ == '__main__':
    unittest.main()
