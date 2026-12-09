from types import SimpleNamespace
import unittest

import torch

from polarenc.slot_diagnostics import diagnose


class FixedReadout:
    training = False
    steps = 2

    def embed_spikes(self, ids, valid):
        positive = torch.where(ids % 2 == 0, 1., -1.) * valid
        return torch.stack((positive, -positive))[:, :, :, None]

    def deep_spikes(self, codes, valid):
        return (codes > 0).float() * valid[None, :, :, None]

    def from_deep(self, deep, valid):
        pooled = deep.sum(dim=(2, 3)) / valid.sum(1)
        margin = pooled[0] + 2 * pooled[1] - 1.75
        return torch.stack((torch.zeros_like(margin), margin), dim=1)

    def __call__(self, ids, valid):
        return self.from_deep(self.deep_spikes(self.embed_spikes(ids, valid), valid), valid), None


class SlotReplayTest(unittest.TestCase):
    def setUp(self):
        self.split = SimpleNamespace(tokens=torch.tensor([[1, 0], [2, 1]]),
                                     mask=torch.tensor([[True, False], [True, True]]),
                                     ids=torch.tensor([3, 7]), labels=torch.tensor([1, 0]))

    def test_exact_margin_changes_and_nonadditive_accuracy(self):
        result = diagnose(FixedReadout(), self.split, 1, 'cpu')
        rows = result['replay']
        self.assertEqual(rows['original']['correct'], 2)
        self.assertEqual([rows[k]['correct'] for k in ('0', '1', 'all')], [1, 1, 1])
        self.assertEqual([rows[k]['mean_abs_margin_delta'] for k in ('0', '1', 'all')], [.75, .50, 1.25])
        self.assertEqual(rows['all']['flip_count'], 1)
        self.assertEqual(result['checks']['additive_logit_max_abs'], 0.)
        self.assertEqual(result['valid_tokens'], 3)
        self.assertEqual(result['collision']['joint']['event_pairs_split_by_sign'], 1)

    def test_fails_when_slots_are_coupled(self):
        class Coupled(FixedReadout):
            def deep_spikes(self, codes, valid):
                result = super().deep_spikes(codes, valid)
                result[1] = result[0]
                return result

        with self.assertRaisesRegex(ValueError, 'unexpectedly altered another slot'):
            diagnose(Coupled(), self.split, 1, 'cpu')

    def test_pause_discards_partial_seed(self):
        polls = iter((False, False, True))
        self.assertIsNone(diagnose(FixedReadout(), self.split, 1, 'cpu', lambda: next(polls)))


if __name__ == '__main__':
    unittest.main()
