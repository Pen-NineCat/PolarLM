"""SHD aggregation and validation-only replay, without official data."""

from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
import unittest

import torch

from ptc_lif.neuron import PTCLIFOutput
from ptc_lif.shd_data import build_cache
from ptc_lif.shd_replay import _batch_stats, _combine, _evaluate, _summarize
from ptc_lif.shd_train import RunConfig, _Classifier


class ReplayStatsTests(unittest.TestCase):
    def test_directional_transitions_use_factual_previous_branch_and_pool_counts(self):
        def f(*values):
            return torch.tensor(values, dtype=torch.float32).reshape(1, 2, 3)

        orig = PTCLIFOutput(f(-1, 0, 1, 2, -1, 0), f(0, 0, 0, 1, 0, 0), f(-1, 0, 1, 1, -1, 0))
        closed = PTCLIFOutput(f(-1, -1, 0, 0, 1, 0), f(0, 0, 0, 0, 0, 0), f(-1, -1, 0, 0, 1, 0))
        fixed = SimpleNamespace(prev_spike=f(-1, -1, 1, 1, 0, 0),
                                prev_voltage=f(-.25, -.5, 1, 2, 0, .125),
                                retained_on=f(-.25, -.5, 1, 2, 0, .125),
                                retained_off=f(-.125, -.625, .75, 2, 0, .125),
                                delta_u=f(-.125, .125, .25, 0, 0, 0),
                                spikes_off=f(0, -1, 0, 1, -1, 0))
        batch = _batch_stats(fixed, orig, closed, torch.tensor([0, 1]), torch.tensor([1, 1]),
                             torch.tensor([0, 1]))
        self.assertEqual([row['histogram_abs_prev'][:5] for row in batch['branches']],
                         [[0, 1, 1, 0, 0], [2, 0, 0, 0, 0], [0, 0, 0, 1, 1]])
        pool = _combine([batch, batch])
        metrics = _summarize(pool)
        self.assertEqual(metrics['neuron_steps'], 12)
        self.assertEqual([r['changes']['any'] for r in metrics['branches']], [4, 0, 2])
        self.assertEqual(metrics['branches'][0]['changes']['gained_firing'], 2)
        self.assertEqual(metrics['branches'][0]['changes']['lost_firing'], 2)
        self.assertEqual(metrics['branches'][2]['mean']['abs_delta_u'], .125)
        self.assertEqual(metrics['closed']['on_minus_off_pp'], 50.)
        self.assertAlmostEqual(metrics['closed']['spike_change_rate'], 4 / 6)
        self.assertEqual(metrics['closed']['spike_changes']['sign_reversal'], 2)

    def test_zero_gate_replay_uses_validation_only_and_preserves_checkpoint(self):
        config = RunConfig('polarity', 3, 4, epochs=1, channels=700, hidden=3, classes=2, batch_size=2)
        model = _Classifier(config)
        cache = build_cache([([.02] * 30, list(range(i, i + 30))) for i in range(4)],
                            [0, 1, 0, 1], kind='train')
        num_calls = []

        def batch(ids, device):
            num_calls.append(ids.tolist())
            self.assertEqual(ids.tolist(), cache.val_ids.tolist())
            return cache.batch(ids, device)

        val = SimpleNamespace(val_ids=cache.val_ids, steps=cache.steps, batch=batch)
        x, labels = cache.batch(cache.val_ids, 'cpu')
        with torch.no_grad():
            accuracy = (model(x).argmax(dim=1) == labels).sum().item() / len(labels)
        state = dict(status='complete', config=asdict(config), best_epoch=1,
                     best_val_accuracy=accuracy, best_model=model.state_dict())
        original = deepcopy(state['best_model'])
        out = _evaluate(state, config, val, torch.device('cpu'), lambda: None)
        self.assertEqual(num_calls, [cache.val_ids.tolist()])
        self.assertEqual(out['metrics']['closed']['prediction_change_rate'], 0)
        self.assertEqual(out['metrics']['closed']['spike_change_rate'], 0)
        self.assertTrue(all(x['changes']['any'] == 0 for x in out['metrics']['branches']))
        self.assertTrue(all(torch.equal(original[k], v) for k, v in state['best_model'].items()))
        self.assertIsNone(_evaluate(state, config, val, torch.device('cpu'), lambda: 'stop'))
        with self.assertRaisesRegex(ValueError, 'does not reproduce'):
            _evaluate(dict(state, best_val_accuracy=-1), config, val, torch.device('cpu'), lambda: None)


if __name__ == '__main__':
    unittest.main()
