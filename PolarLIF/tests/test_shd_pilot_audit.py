import unittest

import torch

from ptc_lif.shd_pilot_audit import _branch_totals, _check_status, _exposed


class PilotAuditTests(unittest.TestCase):
    def test_gate_counts_include_initial_state_and_exclude_last_step(self):
        spikes = torch.tensor([[[1, 0]], [[-1, 1]], [[0, -1]], [[1, 1]]])
        residual = torch.tensor([[[0.5, 0.25]], [[-0.125, 0.75]], [[-0.25, -0.5]], [[9, 9]]])
        counts, sums, hits = _branch_totals(spikes, residual)
        self.assertEqual(counts.tolist(), [2, 4, 2])
        self.assertEqual(sums.tolist(), [1.25, 0.5, 0.625])
        self.assertEqual(hits.tolist(), [[True, True], [True, True], [True, True]])

    def test_exposure_requires_both_signs_and_nonzero_finite_residuals(self):
        self.assertTrue(_exposed([0.001, 0.998, 0.001], [0.125, 0.0, 0.125]))
        self.assertFalse(_exposed([0.002, 0.9975, 0.0005], [0.125, 0.0, 0.125]))
        self.assertFalse(_exposed([0.001, 0.998, 0.001], [0.0, 0.0, 0.125]))
        self.assertFalse(_exposed([0.001, 0.998, 0.001], [float('nan'), 0.0, 0.125]))

    def test_completion_and_earliest_best_epoch_are_checked(self):
        history = [dict(epoch=i, val_accuracy=0.8, train_loss=0.4, val_loss=0.5)
                   for i in (1, 2)]
        row = dict(status='complete', epoch=2, global_step=8, history=history,
                   best_epoch=1, best_val_accuracy=0.8)
        _check_status(row, epochs=2, steps=8)
        with self.assertRaisesRegex(ValueError, 'earliest'):
            _check_status(dict(row, best_epoch=2), epochs=2, steps=8)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            _check_status(dict(row, status='paused'), epochs=2, steps=8)


if __name__ == '__main__':
    unittest.main()
