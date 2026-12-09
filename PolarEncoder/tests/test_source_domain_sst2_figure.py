import unittest
from copy import deepcopy
from math import sqrt
from statistics import mean, stdev
from xml.etree import ElementTree

from polarenc.adaptive_probe_analysis import T_PRIMARY
from polarenc.source_domain_analysis import analyze_positive_counts
from polarenc.source_domain_sst2_figure import paint


def _summary():
    summary = {}
    for stage, shift in (('best', 0), ('final', 4)):
        # Synthetic counts deliberately give four distinct arm means and different stage contrasts.
        rows = {
            seed: {'amazon/MB': 60 + seed + shift, 'amazon/SB': 64 + 2 * seed,
                   'sst2/MB': 70 - seed, 'sst2/SB': 85 - seed + shift}
            for seed in range(10)
        }
        interaction = analyze_positive_counts(rows, n_positive=100, matched_exposure=True, readable=True)
        gaps = [row['amazon/SB'] - row['amazon/MB'] for row in rows.values()]
        average = mean(gaps)
        half_width = T_PRIMARY * stdev(gaps) / sqrt(len(gaps))
        amazon_gap = dict(mean_pp=average, interval_pp=[average - half_width, average + half_width], by_seed_pp=gaps)
        summary[stage] = dict(interaction=interaction, amazon_gap=amazon_gap)
    return summary


class TestPE8XSST2Figure(unittest.TestCase):
    def test_four_recalls_per_stage_and_fixed_target_labels(self):
        summary = _summary()
        original = deepcopy(summary)
        svg = paint(summary)
        self.assertEqual(paint(summary), svg)
        self.assertEqual(summary, original)
        root = ElementTree.fromstring(svg)
        self.assertEqual(root.tag, '{http://www.w3.org/2000/svg}svg')
        for label in ('PE8X', 'Amazon train', 'SST-2 train', 'SST-2 dev', 'not a new blind test',
                      'Selected checkpoint', 'Final checkpoint', 'Positive-class recall', '95% CI', '±2 pp'):
            self.assertIn(label, svg)

        for key, stage in summary.items():
            group = root.find(f'.//{{*}}g[@data-stage="{key}"]')
            marks = group.findall('./{*}g[@data-cell]')
            arm_values = stage['interaction']['arm_values']
            self.assertCountEqual([mark.attrib['data-cell'] for mark in marks], arm_values)
            for mark in marks:
                value = arm_values[mark.attrib['data-cell']]['mean_tpr_percent']
                self.assertIn(f'{value:.2f}%', [text.text for text in mark.findall('./{*}text')])
                track = mark.find('./{*}line')
                left, right = (float(track.attrib[attr]) for attr in ('x1', 'x2'))
                x = float(mark.find('./{*}circle').attrib['cx'])
                self.assertAlmostEqual(x, left + (right - left) * value / 100, delta=0.006)

    def test_pp_contrasts_and_guides_share_one_scale(self):
        summary = _summary()
        root = ElementTree.fromstring(paint(summary))
        axis = {int(line.attrib['data-tick-pp']): float(line.attrib['x1'])
                for line in root.findall('.//{*}line[@data-tick-pp]')}
        left, right = min(axis), max(axis)

        def check_x(actual, value):
            self.assertTrue(left <= value <= right)
            expected = axis[left] + (axis[right] - axis[left]) * (value - left) / (right - left)
            self.assertAlmostEqual(float(actual), expected, delta=0.006)

        guides = root.findall('.//{*}line[@data-guide-pp]')
        self.assertCountEqual([guide.attrib['data-guide-pp'] for guide in guides], ['-2', '2'])
        for guide in guides:
            self.assertEqual(guide.attrib['x1'], guide.attrib['x2'])
            self.assertIn('stroke-dasharray', guide.attrib)
            check_x(guide.attrib['x1'], int(guide.attrib['data-guide-pp']))

        for key, stage in summary.items():
            group = root.find(f'.//{{*}}g[@data-stage="{key}"]')
            for contrast, stats in (('amazon-gap', stage['amazon_gap']), ('interaction', stage['interaction']['primary'])):
                mark = group.find(f'./{{*}}g[@data-contrast="{contrast}"]')
                interval = mark.find('./{*}line[@class="confidence-interval"]')
                check_x(interval.attrib['x1'], stats['interval_pp'][0])
                check_x(interval.attrib['x2'], stats['interval_pp'][1])
                check_x(mark.find('./{*}circle').attrib['cx'], stats['mean_pp'])

    def test_zero_width_intervals_and_out_of_range_input(self):
        summary = _summary()
        for stage in summary.values():
            for stats in (stage['interaction']['primary'], stage['amazon_gap']):
                stats.update(mean_pp=0, interval_pp=[0, 0], by_seed_pp=[0] * 10)
        self.assertIn('0.00 [0.00, 0.00]', paint(summary))
        summary['best']['amazon_gap']['interval_pp'] = [1, 2]
        with self.assertRaisesRegex(ValueError, 'enclose'):
            paint(summary)
        summary = _summary()
        summary['final']['interaction']['arm_values']['sst2/MB']['mean_tpr_percent'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite'):
            paint(summary)
