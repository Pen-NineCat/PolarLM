"""Synthetic-only acceptance checks for B5-P/M exposure and B5-G replay."""

import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from ptc_lif.shd_b5_audit import THRESHOLD_BANDWIDTHS, audit
from ptc_lif.shd_b5_model import B5Classifier


CELLS = ('negative_negative', 'negative_positive', 'positive_negative', 'positive_positive')


def _classifier(gate='spike_sign', reset='mixed', channels=1, device='cpu'):
    config = SimpleNamespace(channels=channels, hidden=channels, classes=2, seed=12, gain=4,
                             gate=gate, reset=reset)
    model = B5Classifier(config).to(device)
    with torch.no_grad():
        model.input.weight.copy_(torch.eye(channels, device=device))
        model.head.weight.zero_()
        model.head.weight[0, 0] = 1
        model.head.bias.copy_(torch.tensor([0., .25], device=device))
        if model.neuron.d is not None:
            plus, minus = math.log(7), math.log(3 / 5)  # beta+ = 7/8 and beta- = 3/8
            model.neuron.f.fill_((plus + minus) / 2 - model.neuron.a[0].item())
            model.neuron.d.fill_((plus - minus) / 2)
    return model


def _four_cells(device='cpu'):
    x = torch.tensor([[-1.5, -1.5, 1.5, 1.5, .5, 0., -1., 1.],
                      [-11 / 16, 11 / 16, -11 / 16, 11 / 16, -1., 1., -1., 1.]],
                     device=device).unsqueeze(-1)
    mask = torch.tensor([[0, 1, 1, 0, 1, 1, 1, 1], [1] * 8], dtype=torch.uint8,
                        device=device).unsqueeze(-1)
    labels = torch.tensor([1, 0, 0, 0, 1, 0, 1, 1], device=device)
    return x, labels, mask


class B5AuditTests(unittest.TestCase):
    def test_four_cells_threshold_neighborhood_and_zero_effect_controls(self):
        model = _classifier()
        x, labels, mask = _four_cells()
        report = audit(model, ((x, labels, mask) for _ in range(1)), replay=True)
        json.dumps(report, allow_nan=False)
        exposure, fixed = report['exposure'], report['replay']['fixed_state']
        self.assertEqual(report['baseline'], {'correct': 5, 'n': 8})
        self.assertEqual(exposure['denominators'], {
            'positions_with_successors': 8, 'positions_without_successors': 8,
            'fired': 6, 'silent': 2, 'nonzero_fired': 4, 'zero_residual': 3,
            'fired_zero_residual': {'negative': 1, 'positive': 1},
        })
        self.assertFalse(exposure['passed'])
        self.assertEqual(exposure['per_channel'][0]['counts'], dict.fromkeys(CELLS, 1))
        self.assertEqual(exposure['per_channel'][0]['masses'], dict.fromkeys(CELLS, .5))
        self.assertEqual(exposure['threshold_bandwidths'], list(THRESHOLD_BANDWIDTHS))
        bands = exposure['all_positions']['threshold_neighborhood']
        self.assertEqual([b['positions'] for b in bands], [3, 3, 7])
        self.assertEqual([b['mass'] for b in bands], [0., 0., 2.])
        self.assertEqual([b['position_fraction'] for b in bands], [3 / 8, 3 / 8, 7 / 8])

        self.assertEqual(fixed['transition_order'], [-1, 0, 1])
        for name, outcome in {'negative_negative': (1, 1), 'negative_positive': (1, 2),
                              'positive_negative': (0, 1), 'positive_positive': (2, 2)}.items():
            row = fixed['cells'][name]
            matrix = [[0] * 3 for _ in range(3)]
            matrix[outcome[0]][outcome[1]] = 1
            self.assertEqual(row['transitions'], matrix)
            self.assertAlmostEqual(row['beta_plus_minus']['mean'], .5, places=6)
            self.assertAlmostEqual(row['baseline_threshold_margin']['mean'], .125, places=6)
            expected = .25 if outcome[0] != outcome[1] else 0.
            self.assertAlmostEqual(row['abs_delta_u']['mean'], expected, places=6)
            self.assertAlmostEqual(row['delta_u']['mean'], expected, places=6)
            self.assertAlmostEqual(row['retained_delta_u']['mean'], expected, places=6)
        for name, n in (('same_sign', 2), ('silent', 2), ('zero_residual', 3)):
            control = fixed['controls'][name]
            self.assertEqual(control['positions'], n)
            self.assertEqual(control['potential_changes'], 0)
            self.assertEqual(control['beta_changes'], 0)
            self.assertEqual(control['spike_changes'], 0)
            self.assertEqual(control['abs_retained_delta_u']['sum'], 0.)

        closed = report['replay']['closed_loop']
        self.assertEqual((closed['baseline_correct'], closed['swapped_correct'], closed['prediction_flips']), (5, 6, 1))
        self.assertEqual((closed['both_correct'], closed['baseline_only_correct'], closed['swapped_only_correct'],
                          closed['neither_correct']), (5, 0, 1, 2))
        margin = closed['score_margins']['true_class_minus_best_other']
        self.assertEqual({k: v['sum'] for k, v in margin.items()},
                         {'baseline': 1.5, 'swapped': 2.5, 'shift': 1., 'abs_shift': 1.})
        confidence = closed['score_margins']['top1_minus_top2']
        self.assertEqual(confidence['shift']['mean'], -.5 / 8)

    def test_exposure_uses_per_channel_count_mass_and_both_spike_sign_coverages(self):
        # Channel 0 is exactly at the 20%/80% mass boundaries. Channel 1
        # lacks one cell position, channel 2 fails negative mass balance,
        # and channel 3 fails negative count balance despite all cells >=128.
        sizes = torch.tensor([[4., .0625, .015625, .015625], [1., .0625, .125, .015625],
                              [4., .0625, .015625, .015625], [1., .0625, .015625, .015625]])
        first = ((1 + sizes) * torch.tensor([-1, -1, 1, 1])[:, None]).repeat_interleave(128, dim=0)
        first[0, 1] = -1.
        extra = torch.zeros(513, 4)
        extra[:, 3] = -1.015625
        first = torch.cat((first, extra))
        masks = torch.tensor([0, 1, 1, 0], dtype=torch.bool).repeat_interleave(128)
        masks = torch.cat((masks, torch.zeros(len(extra), dtype=torch.bool)))
        x = torch.stack((first, torch.zeros_like(first)))
        mask = torch.stack((masks[:, None].expand_as(first), torch.ones_like(first, dtype=torch.bool)))
        labels = torch.zeros(len(first), dtype=torch.long)
        model = _classifier('event', channels=4)
        report = audit(model, ((x, labels, mask),))
        self.assertIsNone(report['replay'])
        exposure = report['exposure']
        self.assertTrue(exposure['passed'])
        self.assertEqual(exposure['effective_channels'], 1)
        a, b, c, d = exposure['per_channel']
        self.assertEqual(a['by_spike_sign']['negative']['discordant_mass_fraction'], .2)
        self.assertEqual(a['by_spike_sign']['positive']['discordant_mass_fraction'], .8)
        self.assertEqual(b['counts']['negative_negative'], 127)
        self.assertEqual(b['fired_zero_residual']['negative'], 1)
        self.assertGreater(c['by_spike_sign']['negative']['discordant_mass_fraction'], .8)
        self.assertLess(d['by_spike_sign']['negative']['discordant_count_fraction'], .2)
        self.assertEqual(exposure['mass_coverage']['negative']['effective_mass'], 640.)
        self.assertEqual(exposure['mass_coverage']['positive']['effective_mass'], 640.)
        self.assertEqual(report['baseline']['correct'], (model(x, mask).argmax(1) == labels).sum().item())

        # Keep the channel ineffective but let its negative states dominate
        # negative mass only. Positive coverage stays unchanged and passes.
        x[0, 128:256, 2] = -10.
        weak = audit(model, ((x, labels, mask),))['exposure']
        self.assertEqual(weak['effective_channels'], 1)
        self.assertLess(weak['mass_coverage']['negative']['fraction'], .8)
        self.assertEqual(weak['mass_coverage']['positive'], exposure['mass_coverage']['positive'])
        self.assertFalse(weak['passed'])

    def test_closed_loop_recomputes_state_instead_of_reusing_factual_state(self):
        x = torch.tensor([1.5, -11 / 16, -.45]).view(-1, 1, 1)
        mask = torch.tensor([True, True, False]).view_as(x)
        labels = torch.tensor([1])
        model = _classifier()
        report = audit(model, [(x, labels, mask)], replay=True)['replay']
        on = model.trace(x, mask)[1].spikes.flatten().tolist()
        swapped = model.trace(x, mask, gate='residual_sign')[1].spikes.flatten().tolist()
        self.assertEqual(on, [1, -1, 0])
        self.assertEqual(swapped, [1, 0, -1])
        fixed = report['fixed_state']['cells']
        self.assertEqual(fixed['positive_negative']['transitions'][0], [0, 1, 0])
        self.assertEqual(fixed['negative_positive']['transitions'][1], [0, 1, 0])
        self.assertEqual(report['closed_loop']['prediction_flips'], 0)
        self.assertEqual(report['closed_loop']['score_margins']['true_class_minus_best_other']['abs_shift']['sum'], 0)

    def test_signed_gate_swap_preserves_both_direct_ternary_transition_directions(self):
        x = torch.tensor([9., 5.]).view(-1, 1, 1)
        mask = torch.tensor([True, False]).view_as(x)
        labels = torch.tensor([1])
        for gate, source, target, signed_delta in (('spike_sign', 0, 2, 4.), ('residual_sign', 2, 0, -4.)):
            with self.subTest(gate=gate):
                report = audit(_classifier(gate), [(x, labels, mask)], replay=True)['replay']
                row = report['fixed_state']['cells']['positive_negative']
                self.assertEqual(row['transitions'][source][target], 1)
                self.assertAlmostEqual(row['delta_u']['mean'], signed_delta, places=6)
                self.assertAlmostEqual(row['abs_delta_u']['mean'], 4., places=6)

    def test_threshold_bandwidth_endpoints_are_inclusive(self):
        x = torch.tensor([[0., 0., 0., 0., 0.], [1., 1.015625, -.9375, -1.25, 1.2501]]).unsqueeze(-1)
        model = _classifier('event', 'standard')
        report = audit(model, [(x, torch.zeros(5, dtype=torch.long), None)])
        bands = report['exposure']['all_positions']['threshold_neighborhood']
        self.assertEqual([b['positions'] for b in bands], [2, 3, 4])

    def test_streams_ragged_batches_and_preserves_empty_denominators(self):
        model = _classifier(reset='standard')
        x = torch.tensor([[1.5, -1., 0.], [.5, -1.1, 1.], [-2., 0., .5]]).unsqueeze(-1)
        labels = torch.tensor([0, 1, 1])
        single = audit(model, [(x, labels, None)], replay=True)
        with patch('ptc_lif.shd_b5_audit._REDUCTION_POSITIONS', 2):
            chunked = audit(model, ((x[:, i:j], labels[i:j], None) for i, j in [(0, 2), (2, 3)]), replay=True)
        self.assertEqual(single, chunked)
        self.assertEqual(single['replay']['closed_loop']['prediction_flips'], 0)
        report = audit(model, [(x[:1], labels, None)], replay=True)
        self.assertEqual(report['baseline']['n'], 3)
        self.assertEqual(report['exposure']['denominators']['positions_with_successors'], 0)
        self.assertIsNone(report['exposure']['mass_coverage']['positive']['fraction'])
        self.assertIsNone(report['replay']['fixed_state']['cells']['negative_negative']['delta_u']['mean'])
        self.assertFalse(report['exposure']['passed'])
        json.dumps(report, allow_nan=False)

    def test_rejects_empty_nonfinite_and_unsigned_replays(self):
        model = _classifier()
        x, labels, mask = _four_cells()
        with self.assertRaisesRegex(ValueError, 'at least one batch'):
            audit(model, iter(()))
        with self.assertRaisesRegex(ValueError, 'requires spike_sign or residual_sign'):
            audit(_classifier('event'), [(x, labels, mask)], replay=True)
        x[0, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            audit(model, [(x, labels, mask)], replay=True)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_fp32_under_deterministic_algorithms(self):
        original = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            target = _classifier(device='cuda')
            actual = audit(target, [_four_cells(device='cuda')], replay=True)
        finally:
            torch.use_deterministic_algorithms(original, warn_only=warn_only)
        expected = audit(_classifier(), [_four_cells()], replay=True)
        self.assertEqual(actual['baseline'], expected['baseline'])
        self.assertEqual(actual['exposure'], expected['exposure'])
        self.assertEqual(actual['replay']['closed_loop'], expected['replay']['closed_loop'])
        for k in CELLS:
            actual_row = actual['replay']['fixed_state']['cells'][k]
            expected_row = expected['replay']['fixed_state']['cells'][k]
            self.assertEqual(actual_row['transitions'], expected_row['transitions'])
            self.assertAlmostEqual(actual_row['abs_delta_u']['mean'], expected_row['abs_delta_u']['mean'], places=6)


if __name__ == '__main__':
    unittest.main()
