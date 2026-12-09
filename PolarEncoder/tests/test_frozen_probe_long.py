from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from polarenc import frozen_probe_long as long
from polarenc.frozen_probe_model import ProbeJob
from polarenc.pilot import digest_object
from polarenc.runner import Stop, atomic_json, configure_device, read_checkpoint, train
from test_frozen_probe_model import PROBE_SEED, fake_data, source_fixture


class FrozenProbeLongTest(unittest.TestCase):
    def compare_exact(self, left, right):
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.compare_exact(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            for a, b in zip(left, right, strict=True):
                self.compare_exact(a, b)
        else:
            self.assertEqual(left, right)

    def test_extend_completed_checkpoint_then_pause_matches_uninterrupted(self):
        device, data = configure_device('cpu'), fake_data()
        source, _, state = source_fixture('signed')
        job = ProbeJob(source, state, 'abs', PROBE_SEED, epochs=3, batch_size=4)
        quiet = lambda *_, **__: None
        with TemporaryDirectory() as tmp:
            parent, direct, extended = (Path(tmp) / s for s in ('parent', 'direct', 'extended'))
            self.assertEqual(train(replace(job, epochs=1), data, parent, 'parent', device, emit=quiet), 'complete')
            orig_bytes = (parent / 'resume.pt').read_bytes()
            first = read_checkpoint(parent, 'parent', complete=True)
            long._assert_complete(first, state, 1, 3)
            long._install(first, extended, 'extended')
            imported = read_checkpoint(extended, 'extended')
            self.assertFalse(imported['complete'])
            for k in first.keys() - {'identity', 'complete'}:
                self.compare_exact(first[k], imported[k])
            self.assertEqual(train(job, data, extended, 'extended', device, max_new_steps=2, emit=quiet), 'paused')
            partial = read_checkpoint(extended, 'extended')
            long._install(first, extended, 'extended')  # must not roll progress back on resume
            self.assertEqual((partial['completed_steps'], read_checkpoint(extended, 'extended')['completed_steps']), (5, 5))
            self.assertEqual(train(job, data, extended, 'extended', device, emit=quiet), 'complete')
            self.assertEqual(train(job, data, direct, 'direct', device, emit=quiet), 'complete')
            a, b = read_checkpoint(extended, 'extended', complete=True), read_checkpoint(direct, 'direct', complete=True)
            with patch.object(long, 'FROM_EPOCH', 1), patch.object(long, 'TO_EPOCH', 3):
                long._audit_extension(first, a, job, 3)
            for key in ('model', 'optimizer', 'rng', 'best', 'calibration', 'params', 'completed_steps'):
                self.compare_exact(a[key], b[key])
            self.assertEqual((parent / 'resume.pt').read_bytes(), orig_bytes)

    def test_gate_never_opens_archive_for_partial_matrix(self):
        from polarenc import frozen_probe_long_panel as panel
        plan = {'cells': {'seed-00/signed': {}, 'seed-00/abs': {}}}
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            atomic_json(base / 'plan.json', plan)
            atomic_json(base / 'summary.json', dict(status='paused', complete_cells=1, plan_digest=digest_object(plan)))
            args = SimpleNamespace(directory=base, minutes=None, archive=base / 'never-opened')
            with (patch.object(long, '_context', return_value=(plan, {}, None, None)),
                  patch.object(panel, 'load_long_panel') as load):
                with self.assertRaisesRegex(ValueError, 'before opening'):
                    long._evaluate(args, Stop())
                load.assert_not_called()

    def test_diagnostic_separates_improvement_from_other_arm_decline(self):
        labels = [0, 0, 1, 1]
        def score(predictions):
            ok = [a == b for a, b in zip(labels, predictions, strict=True)]
            return dict(n=4, correct=sum(ok), accuracy=sum(ok)/4, nll=.5, ids=[0, 1, 2, 3],
                        predictions=predictions, correctness=ok)
        # The gap declines by 25 pp, but the abs arm did not get more accurate.
        cells = {(s, e, a): score(labels if a == 'signed' and e == 6 else [0, 0, 0, 1])
                 for s in long.SEEDS for e in (6, 24) for a in long.ARMS}
        result = long._diagnose(cells, SimpleNamespace(labels=torch.tensor(labels), ids=torch.arange(4)))
        self.assertEqual(result['gap_shrunk_pp'], {'mean': 25., 'range': [25., 25.]})
        self.assertEqual(result['gain_pp']['abs']['mean'], 0.)
        self.assertEqual(result['gain_pp']['signed']['mean'], -25.)
        self.assertEqual(result['per_seed']['0']['6']['signed_only'], 1)


if __name__ == '__main__':
    unittest.main()
