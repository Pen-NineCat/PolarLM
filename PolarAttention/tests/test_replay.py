"""D1 training-only gates and small end-to-end replay (no official corpus)."""
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import torch
from polarenc import runner

from polarattn import replay, replay_analysis, replay_metrics
from polarattn.model import PAClassifier
from polarattn.pilot_protocol import digest


class ReplayTest(TestCase):
    def test_wrong_authorization_precedes_training_data_and_budget(self):
        body = {'kind': replay.VERSION, 'active_budget_seconds': replay._BUDGET}
        plan = {**body, 'plan_id': digest(body)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'replay'
            output.mkdir()
            runner.atomic_json(output / 'plan.json', plan)
            with patch.object(replay, '_training') as training, patch.object(replay, 'fitting_data') as fitting:
                with self.assertRaisesRegex(ValueError, 'exact prepared'):
                    replay.run(output, root / 'training', root / 'absent.tsv', 'cpu', approve_plan='wrong')
                training.assert_not_called()
                fitting.assert_not_called()
            self.assertFalse((output / 'budget.json').exists())

    def test_internal_batch_controls_and_classification_recompute(self):
        torch.manual_seed(902)
        model = PAClassifier(12, qk_mode='signed', mapping='pow2_l1', width=8, heads=2, steps=2,
                             max_len=8, ff_width=12).eval()
        x = torch.tensor([[1, 5, 2], [6, 0, 0], [2, 7, 0]])
        mask = x.ne(0)
        labels, ids = torch.tensor([0, 1, 0]), torch.tensor([2, 4, 7])
        metrics = replay._accumulators(0, 'pow2_l1')
        with torch.inference_mode():
            checks = replay._batch(model, x, mask, ids, labels, 0, metrics, trusted_forward=True)
        self.assertTrue(checks['gauge_scores'])
        self.assertTrue(checks['support'])
        for key, accumulator in metrics.items():
            record = accumulator.finalize()
            replay_metrics.validate_metrics(record, n_rows=3)
            if key.startswith('a/'):
                self.assertTrue(all(g['score_changed'] == 0 for g in record['length_buckets'].values()))
            if key == 'b/original':
                self.assertEqual(record['classification']['native'], record['classification']['branch'])
                self.assertEqual(record['deep']['hard_flips'], 0)

    def test_seed_pairing_and_factorial_contrast(self):
        sources = []
        for i in range(10):
            for base in replay_analysis.BASES:
                variants = {name: {'pp': i / 2} for name in replay._branches(base)}
                for name, effect in zip(('a/mass_x_shape_p', 'a/mass_p_shape_x', 'a/mass_x_shape_x'), (2, 3, 9)):
                    variants[name]['pp'] += effect
                sources.append({'seed': i, 'base': base, 'branches': variants})
        expected = {'mass_change_at_p_shape': 2., 'shape_change_at_p_mass': 3., 'mass_by_shape_interaction': 4.,
                    'mass_factor': 4., 'shape_factor': 5.}
        result = replay_analysis.summarize(sources[::-1])['bases']['max_gap2']['d1_a']
        for name, value in expected.items():
            estimate = result[name]['estimates']['pp']
            self.assertEqual(estimate['per_seed'], [value] * 10)
            self.assertEqual(estimate['ci95'], [value, value])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            replay_analysis.summarize(sources[:-1] + sources[:1])
