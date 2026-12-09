from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from polarenc import frozen_probe as probe
from polarenc.pilot import digest_object
from polarenc.runner import Stop, atomic_json


class FrozenProbeOrchestrationTests(unittest.TestCase):
    def test_partial_training_does_not_open_archive(self):
        plan = {'cells': {'seed-00/signed': {}, 'seed-00/abs': {}}}
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            atomic_json(directory / 'plan.json', plan)
            atomic_json(directory / 'summary.json', dict(status='paused', plan_digest=digest_object(plan),
                                                         complete_cells=1, checkpoint_sha256={}))
            args = SimpleNamespace(minutes=None, device='cpu', train=None, archive=directory / 'not-opened.tar.gz')
            with (patch.object(probe, 'configure_device'), patch.object(probe, 'prepare'),
                  patch.object(probe, 'recorded_environment'),
                  patch.object(probe, '_make_plan', return_value=(plan, {})),
                  patch.object(probe, '_sha_file') as read_archive):
                with self.assertRaisesRegex(ValueError, 'Complete frozen matrix'):
                    probe._evaluate_locked(args, directory, directory, Stop())
                read_archive.assert_not_called()

    def test_exact_input_overlap_respects_masks_and_can_stop(self):
        train = SimpleNamespace(tokens=torch.tensor([[1, 2], [2, 0]]),
                                mask=torch.tensor([[True, True], [True, False]]))
        other = SimpleNamespace(tokens=torch.tensor([[2, 0], [1, 2], [1, 0]]),
                                mask=torch.tensor([[True, False], [True, False], [True, False]]))
        self.assertEqual(probe._exact_input_overlap(train, other, lambda: False), 1)
        self.assertIsNone(probe._exact_input_overlap(train, other, lambda: True))

    def test_prefix_tensor_or_key_change_is_rejected(self):
        source = {'embed.projection.bias': torch.ones(3), 'head.bias': torch.ones(2)}
        probe._assert_prefix({'embed.projection.bias': torch.ones(3), 'head.bias': torch.zeros(2)}, source)
        with self.assertRaisesRegex(ValueError, 'differs'):
            probe._assert_prefix({'embed.projection.bias': torch.zeros(3)}, source)
        with self.assertRaisesRegex(ValueError, 'keys'):
            probe._assert_prefix({}, source)

    def test_saved_score_checksum_is_verified(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'predictions.json'
            metadata, score = {'run_digest': 'test'}, {'predictions': [0, 1]}
            record = dict(metadata=metadata, score=score, record_digest=digest_object(score))
            atomic_json(path, record)
            self.assertEqual(probe._resume_score(path, metadata), score)
            record['score'] = {'predictions': [1, 1]}
            atomic_json(path, record)
            with self.assertRaisesRegex(ValueError, 'changed'):
                probe._resume_score(path, metadata)


if __name__ == '__main__':
    unittest.main()
