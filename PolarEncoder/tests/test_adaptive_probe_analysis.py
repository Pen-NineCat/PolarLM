import unittest

from polarenc.adaptive_probe_analysis import T_AUXILIARY, T_PRIMARY, analyze_correct_counts


class TestAdaptiveProbeAnalysis(unittest.TestCase):
    def run_fixed(self, values, **kwargs):
        return analyze_correct_counts(dict.fromkeys(range(10), values), n=8000,
                                      controlled_exposure=kwargs.get('exposure', True),
                                      readable_baseline=kwargs.get('readable', True))

    def test_within_seed_interaction_and_compensation_with_base_values(self):
        s = self.run_fixed(dict(FS=5600, FA=5200, US=5680, UA=5680))
        self.assertAlmostEqual(T_PRIMARY, 2.2621571628540993)
        self.assertGreater(T_AUXILIARY, T_PRIMARY)
        self.assertEqual(s['arm_values']['FA']['mean_accuracy_percent'], 65.)
        self.assertEqual(s['support']['folded_gain']['mean_pp'], 6.)
        self.assertEqual(s['interaction']['interval_pp'], [5., 5.])
        self.assertEqual(s['primary_status'], 'practical_positive_interaction')
        self.assertEqual(s['compensation_status'], 'compensation_to_practical_equivalence_in_this_setting')

    def test_signed_decline_does_not_qualify_as_folded_improvement(self):
        s = self.run_fixed(dict(FS=5600, FA=5200, US=5200, UA=5200))
        self.assertEqual(s['interaction']['mean_pp'], 5.)
        self.assertEqual(s['support']['folded_gain']['mean_pp'], 0.)
        self.assertEqual(s['compensation_status'], 'folded_compensation_not_established')

    def test_gates_and_strict_boundaries(self):
        line = dict(FS=5600, FA=5200, US=5600, UA=5240)
        self.assertEqual(self.run_fixed(line)['interaction']['interval_pp'], [.5, .5])
        self.assertEqual(self.run_fixed(line)['primary_status'], 'undetermined')
        self.assertIn('without_gates', self.run_fixed(line, exposure=False)['compensation_status'])
        with self.assertRaises(ValueError):
            analyze_correct_counts(dict.fromkeys(range(9), line), n=8000,
                                   controlled_exposure=True, readable_baseline=True)
