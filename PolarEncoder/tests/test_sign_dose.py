from collections import Counter
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import math

import torch

from polarenc import sign_dose as exp
from polarenc.runner import Job, Stop, configure_device, read_checkpoint, train
from polarenc.sign_dose_model import DoseJob


class SignDoseTaskTests(unittest.TestCase):
    def test_matrix_nested_balanced_and_separate_from_smoke(self):
        smoke, full = exp.matrix(True), exp.matrix(False)
        self.assertEqual(smoke, {0: {0: (), 2: (0, 1), 4: (0, 1, 2, 3)}})
        self.assertEqual(len(full), 10)
        self.assertTrue(all(set(row) == {0, 1, 2, 4} and set(row[1]) < set(row[2]) for row in full.values()))
        self.assertEqual(Counter(i for row in full.values() for i in row[1]), {0: 3, 1: 3, 2: 2, 3: 2})
        self.assertEqual(Counter(i for row in full.values() for i in row[2]), {0: 5, 1: 5, 2: 5, 3: 5})
        self.assertEqual(len(set(row[2] for row in full.values())), 6)

    def test_actual_command_refuses_before_source_reads_without_approval(self):
        with patch.object(exp, '_source') as source, patch.object(exp, 'prepare') as prepare, redirect_stderr(StringIO()) as err:
            with self.assertRaises(SystemExit) as exit_info:
                exp.main(['train', '--source', 'would-not-open'])
        self.assertEqual(exit_info.exception.code, 2)
        self.assertIn('--authorize-training', err.getvalue())
        source.assert_not_called()
        prepare.assert_not_called()

    def test_unapproved_internal_entry_is_also_rejected(self):
        with patch.object(exp, '_source') as source:
            with self.assertRaisesRegex(ValueError, 'not authorized'):
                exp._run(SimpleNamespace(command='train', authorize_training=False), None, None, None)
        source.assert_not_called()

    def test_matching_smoke_is_required_before_actual_data_preparation(self):
        args = SimpleNamespace(command='train', authorize_training=True, device='cpu',
                               train='would-not-open', smoke_directory='missing')
        jobs = {0: Job(0, .2, 'signed')}
        tensor = torch.zeros((5, 128))
        with (patch.object(exp, '_source', return_value=({}, jobs, {})),
              patch.object(exp, 'recorded_environment'), patch.object(exp, '_source_state',
                                                                       return_value={'token_embedding.weight': tensor}),
              patch.object(exp, '_plan'), patch.object(exp, 'prepare') as prepare,
              patch.object(exp, '_approved_smoke', side_effect=ValueError('gate'))):
            with self.assertRaisesRegex(ValueError, 'gate'):
                exp._run(args, None, None, None)
        prepare.assert_not_called()

    def test_synthetic_data_and_saved_cursor_resume(self):
        device = configure_device('cpu')
        source = Job(0, .2, 'signed', steps=4, width=8, heads=2, ff_width=16, max_len=8)
        source_state = source.model(23).state_dict()
        data = exp.synthetic_data(23, 8)
        self.assertEqual(exp.synthetic_data(23, 8).fingerprint, data.fingerprint)
        self.assertEqual((len(data.train.labels), len(data.valid.labels)), (32, 16))
        self.assertFalse(bool(torch.isin(data.train.ids, data.valid.ids).any()))
        job = DoseJob(source_job=source, source_state=source_state, signed_slots=(0, 1), seed=4200,
                      epochs=1, batch_size=8)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            stop = Stop()
            self.assertTrue(exp._forced_resume(job, data, directory, 'test', device, stop, math.inf, lambda: False))
            first = read_checkpoint(directory, 'test')
            self.assertEqual((first['complete'], first['next_batch'], first['completed_steps']), (False, 1, 1))
            self.assertTrue(exp._forced_resume(job, data, directory, 'test', device, stop, math.inf, lambda: False))
            self.assertEqual(train(job, data, directory, 'test', device, emit=lambda *_, **__: None), 'complete')
            self.assertEqual(read_checkpoint(directory, 'test', complete=True)['completed_steps'], 4)


if __name__ == '__main__':
    unittest.main()
