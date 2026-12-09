import unittest
from copy import deepcopy
from xml.etree import ElementTree as ET

from polarenc.adaptive_eval_figure import paint
from polarenc.adaptive_probe_analysis import ARMS, SEEDS, analyze_correct_counts


_NS = {'s': 'http://www.w3.org/2000/svg'}


def _analysis(counts):
    return analyze_correct_counts(counts, n=10000, controlled_exposure=True, readable_baseline=True)


class TestAdaptiveEvalFigure(unittest.TestCase):
    def test_svg_consumes_both_aggregate_analyses(self):
        best = _analysis({seed: dict(FS=7300, FA=7000, US=7360, UA=7210 + 10 * seed) for seed in SEEDS})
        final = _analysis({seed: dict(FS=7350, FA=7080, US=7520, UA=7250 - 10 * seed) for seed in SEEDS})
        summary = {'best': {'analysis': best}, 'final': {'analysis': final}}
        original = deepcopy(summary)
        root = ET.fromstring(paint(summary))
        self.assertEqual(summary, original)
        self.assertEqual(root.attrib['role'], 'img')
        self.assertIn('±0.5 pp practical margin', ''.join(root.itertext()))
        reference_xs = []
        for phase, analysis in (('best', best), ('final', final)):
            panel = root.find(f'.//s:g[@data-checkpoint="{phase}"]', _NS)
            text = {element.text for element in panel.findall('s:text', _NS)}
            for arm in ARMS:
                value = analysis['arm_values'][arm]['mean_accuracy_percent']
                self.assertIn(f'{arm} {value:.2f}%', text)
                self.assertIsNotNone(panel.find(f's:circle[@data-arm="{arm}"]', _NS))
            interaction = analysis['interaction']
            lo, hi = interaction['interval_pp']
            self.assertIn(f'Mean {interaction["mean_pp"]:+.2f} pp · 95% CI [{lo:+.2f}, {hi:+.2f}] pp', text)
            interval = panel.find('s:line[@data-interval="95%"]', _NS)
            self.assertLess(float(interval.attrib['x1']), float(interval.attrib['x2']))
            seed_points = panel.findall('s:circle[@data-seed]', _NS)
            self.assertEqual([int(point.attrib['data-seed']) for point in seed_points], list(SEEDS))
            for seed, value, point in zip(SEEDS, interaction['by_seed_pp'], seed_points, strict=True):
                self.assertEqual(point.find('s:title', _NS).text, f'Seed {seed}: {value:+.2f} pp')
            references = {float(line.attrib['data-reference-pp']): float(line.attrib['x1'])
                          for line in panel.findall('s:line[@data-reference-pp]', _NS)}
            self.assertEqual(set(references), {-.5, 0, .5})
            self.assertLess(references[-.5], references[0])
            self.assertLess(references[0], references[.5])
            reference_xs.append(references)
        self.assertEqual(*reference_xs)  # Both checkpoint rows use the same interaction scale.

    def test_flat_extreme_accuracy_and_degenerate_interval(self):
        for count in (0, 10000):
            with self.subTest(count=count):
                analysis = _analysis({seed: dict.fromkeys(ARMS, count) for seed in SEEDS})
                root = ET.fromstring(paint({phase: {'analysis': analysis} for phase in ('best', 'final')}))
                panel = root.find('.//s:g[@data-checkpoint="best"]', _NS)
                arms = panel.findall('s:circle[@data-arm]', _NS)
                self.assertEqual(len(arms), 4)
                self.assertEqual(len({arm.attrib['cy'] for arm in arms}), 1)
                points = panel.findall('s:circle[@data-seed]', _NS)
                self.assertEqual(len({point.attrib['cy'] for point in points}), 10)
                self.assertEqual(len({point.attrib['cx'] for point in points}), 1)
                interval = panel.find('s:line[@data-interval="95%"]', _NS)
                self.assertEqual(interval.attrib['x1'], interval.attrib['x2'])


if __name__ == '__main__':
    unittest.main()
