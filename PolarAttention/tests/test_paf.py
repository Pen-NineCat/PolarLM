"""PA-F orchestration and exact paired statistics, synthetic only."""
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import torch
from polarenc import runner

from polarattn import paf, paf_analysis, paf_head, paf_review
from polarattn.pilot_protocol import digest


class PAFAuditTest(TestCase):
    def test_exact_equivalence_boundary_and_directions(self):
        check = paf_analysis._accuracy_contrast
        self.assertEqual(check([0]*10, 200)['verdict'], 'approximately_equivalent')
        self.assertEqual(check([1]*10, 200)['verdict'], 'undetermined')
        self.assertFalse(check([1]*10, 200)['folded_not_materially_worse'])
        self.assertEqual(check([2]*10, 200)['verdict'], 'signed_practical_advantage')
        self.assertEqual(check([-1]*10, 200)['verdict'], 'undetermined')
        self.assertEqual(check([-2]*10, 200)['verdict'], 'folded_practical_advantage')

    def test_fixed_zero_and_average_rank(self):
        compare = paf_analysis.compare([0, 1, 0, 1], [0., 0., -1., 1.], [1., 0., -1., 1.])
        self.assertEqual(compare['arms']['signed']['correct'], 3)
        self.assertEqual(compare['arms']['signed']['auroc'], 0.875)
        self.assertEqual(paf_review._review_arm([0, 1, 0, 1], [0., 0., -1., 1.], compare['arms']['signed']), 3)
        self.assertEqual(compare['arms']['folded']['correct'], 2)
        self.assertEqual(compare['paired'], {'both_correct': 2, 'both_wrong': 1, 'signed_only': 1, 'folded_only': 0,
                                             'prediction_flips': 1})

    def test_readout_audit_and_cached_fit_binding(self):
        gen = torch.Generator(device='cpu').manual_seed(81)
        n, d = 96, paf_head.FEATURE_DIM
        fit = {'signed': torch.randn(n, d, generator=gen), 'folded': torch.randn(n, d, generator=gen),
               'labels': torch.arange(n) % 2}
        plan = {'head_recipe': paf._head_recipe(), 'panels': {'fit': {'n': n, 'tensors': {'class_counts': [48, 48]}}}}
        original_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'probe.pt'
                ident = {'seed': 0}
                self.assertIsNone(paf._fit(path, ident, plan, fit, 'fit-hash', lambda: True))
                self.assertFalse(path.exists())
                result = paf._fit(path, ident, plan, fit, 'fit-hash', lambda: False)
                paf._verify_probe_objective(fit, result, plan['head_recipe'])
                loaded = paf._fit(path, ident, plan, fit, 'fit-hash', lambda: False)
                self.assertEqual(loaded['receipt'], result['receipt'])
                with self.assertRaisesRegex(ValueError, 'wrong fitting cache'):
                    paf._fit(path, ident, plan, fit, 'other-hash', lambda: False)
                bad = {**result, 'center': result['center'] + .01}
                with self.assertRaisesRegex(ValueError, 'fit-only scaling'):
                    paf._verify_probe_objective(fit, bad, plan['head_recipe'])
        finally:
            torch.set_num_threads(original_threads)

    def test_approval_precedes_artifact_dependency_and_input_read(self):
        body = {'kind': paf.VERSION, 'active_budget_seconds': paf._BUDGET}
        plan = {**body, 'plan_id': digest(body)}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            out = p / 'out'
            out.mkdir()
            runner.atomic_json(out / 'plan.json', plan)
            with patch.object(paf, '_dependencies') as dependencies, patch.object(paf, 'fitting_data') as fit:
                with self.assertRaisesRegex(ValueError, 'exact frozen'):
                    paf.run(out, p / 'training', p / 'd1', p / 'train.tsv', 'cpu', approve_plan='wrong')
                dependencies.assert_not_called()
                fit.assert_not_called()
            self.assertFalse((out / 'budget.json').exists())
