import copy
import json
import unittest
from collections import UserDict

from polarattn.pilot_gate import evaluate_dose


STEPS, HEADS, WIDTH = 2, 2, 8
VALID_N, EXPECTED_STEPS, DISCRETE_PARAMETERS = 100, 52, 1000
ARMS = (
    ('signed', 'pow2_l1'), ('signed', 'max_gap2'), ('signed', 'softmax'),
    ('magnitude', 'pow2_l1'), ('magnitude', 'max_gap2'), ('magnitude', 'softmax'),
    ('binary', 'pow2_l1'), ('binary', 'max_gap2'), ('continuous', 'softmax'),
)


def grid(value):
    return [[value for _ in range(HEADS)] for _ in range(STEPS)]


def quant(mode, denominator, *, qk):
    event = denominator // 5
    neg = event // 2
    pos = event if mode == 'binary' else event - neg
    values = dict(pos=pos, neg=neg, event=event, near_pos=0, near_neg=0, tie_pos=0, tie_neg=0,
                  denominator=denominator, theta=0.5, window=0.25)
    return {key: grid(value) if qk else [value] * STEPS for key, value in values.items()}


def dose(*, length=20):
    rows = VALID_N * length
    pairs = rows * length
    active = max(rows, pairs // 20)
    bucket_with_rows = '1' if length == 1 else '2-7' if length < 8 else '8-31' if length < 32 else '32+'
    cells = []
    for seed in (100, 101):
        for mode, mapping in ARMS:
            hard = mode != 'continuous'
            signed = mode == 'signed'
            neg = active // 5 if signed else 0
            positive = active - neg
            counts = dict(legal_pairs=pairs, legal_product_coordinates=pairs * (WIDTH // HEADS),
                          score_pos=positive, score_neg=neg, score_zero=pairs - active,
                          valid_rows=rows, zero_score_rows=0, empty_rows=VALID_N * (32 - length),
                          coactive_pairs=active if hard else None, coactive_products=2 * active if hard else None,
                          same_products=(2 * active - neg) if signed else None, opposite_products=neg if signed else None)
            mixing = {key: grid(value) if value is not None else None for key, value in counts.items()}
            mixing['buckets'] = {}
            for key in ('1', '2-7', '8-31', '32+'):
                nrows = rows if key == bucket_with_rows else 0
                bucket = dict(rows=nrows, zero_score_rows=0, nonzero_weight_rows=nrows,
                              l1_sum=float(nrows), cancellation_sum=0.0, max_abs_weight_sum=float(nrows),
                              context_rms_sum=0.0, abs_weight_entropy_sum=0.0)
                mixing['buckets'][key] = {metric: grid(value) for metric, value in bucket.items()}
            audit = dict(n=VALID_N, correct=55, best_epoch=3, mixing=mixing,
                         quantizers={site: quant(mode if qk else 'binary', rows * (WIDTH // HEADS if qk else WIDTH), qk=qk)
                                     if hard or not qk else None
                                     for site, qk in (('embed', False), ('deep', False), ('q', True), ('k', True))})
            cells.append(dict(seed=seed, qk_mode=mode, mapping=mapping, completed_steps=EXPECTED_STEPS,
                              params=DISCRETE_PARAMETERS - (0 if hard else 2 * STEPS * HEADS), audit=audit))
    return cells


def evaluate(cells, **overrides):
    args = dict(steps=STEPS, heads=HEADS, width=WIDTH, discrete_parameters=DISCRETE_PARAMETERS,
                expected_steps=EXPECTED_STEPS, valid_n=VALID_N, majority_correct=50)
    return evaluate_dose(cells, **(args | overrides))


def choose(cells, *, seed=100, mode='signed', mapping='pow2_l1'):
    return next(c for c in cells if (c['seed'], c['qk_mode'], c['mapping']) == (seed, mode, mapping))


def set_count(cell, site, *, pos, neg, step=0, head=0):
    q = cell['audit']['quantizers'][site]
    binary = (site in ('embed', 'deep') or cell['qk_mode'] == 'binary')
    for key, value in dict(pos=pos, neg=neg, event=pos if binary else pos + neg).items():
        if site in ('embed', 'deep'):
            q[key][step] = value
        else:
            q[key][step][head] = value


def set_exposure(cell, *, pairs, pos, neg, same, opposite, zero_rows, step=0, head=0):
    mix = cell['audit']['mixing']
    total = mix['legal_pairs'][step][head]
    for key, value in dict(coactive_pairs=pairs, coactive_products=same + opposite,
                           same_products=same, opposite_products=opposite,
                           score_pos=pos, score_neg=neg, score_zero=total - pos - neg,
                           zero_score_rows=zero_rows).items():
        mix[key][step][head] = value
    long = mix['buckets']['8-31']
    long['zero_score_rows'][step][head] = zero_rows
    if cell['mapping'] == 'pow2_l1':
        nonzero = long['rows'][step][head] - zero_rows
        long['nonzero_weight_rows'][step][head] = nonzero
        long['l1_sum'][step][head] = float(nonzero)
        long['max_abs_weight_sum'][step][head] = float(nonzero)


class TestPilotGate(unittest.TestCase):
    def test_exact_boundaries_report_counts_and_ignore_continuous_site_rates(self):
        cells = dose()
        s = choose(cells)
        set_exposure(s, pairs=2000, pos=1600, neg=400, same=3600, opposite=400, zero_rows=500)
        set_exposure(s, pairs=2000, pos=400, neg=1600, same=400, opposite=3600, zero_rows=500, head=1)
        set_count(s, 'q', pos=136, neg=1224)  # 17% events at negative share 90%
        set_count(s, 'k', pos=1656, neg=184)  # 23% events at negative share 10%
        c = choose(cells, mode='continuous', mapping='softmax')
        set_count(c, 'embed', pos=0, neg=0)
        set_count(c, 'deep', pos=6400, neg=0)
        original = copy.deepcopy(cells)

        result = evaluate(list(reversed(cells)))
        self.assertTrue(result['passed'], result['failures'])
        self.assertEqual(result['failures'], [])
        self.assertEqual(evaluate([UserDict(cell) for cell in cells]), result)
        self.assertEqual(cells, original)
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(result['cells']), 18)
        self.assertEqual(len(result['rate_spreads']), 2 * (2 * STEPS + 2 * STEPS * HEADS))
        keys = [(r['seed'], r['qk_mode'], r['mapping']) for r in result['cells']]
        self.assertEqual(keys, sorted(keys))
        reports = {(r['seed'], r['qk_mode'], r['mapping']): r for r in result['cells']}
        signed = reports[(100, 'signed', 'pow2_l1')]
        self.assertEqual(signed['quantizers']['q'][0][0]['denominator'], 8000)
        self.assertEqual(signed['quantizers']['q'][0][0]['event_rate'], 0.17)
        self.assertEqual(signed['quantizers']['q'][0][0]['negative_event_share'], 0.9)
        self.assertEqual(signed['mixing'][0][0]['coactive_pair_rate'], 0.05)
        self.assertEqual(signed['mixing'][0][0]['negative_score_rate'], 0.01)
        self.assertEqual(signed['mixing'][0][0]['opposite_product_share'], 0.1)
        self.assertEqual(signed['mixing'][0][0]['long_zero_score_rate'], 0.25)
        self.assertEqual(signed['mixing'][0][1]['opposite_product_share'], 0.9)
        continuous = reports[(100, 'continuous', 'softmax')]
        self.assertEqual(continuous['quantizers']['embed'][0]['event_rate'], 0)
        self.assertEqual(continuous['quantizers']['deep'][0]['event_rate'], 0.4)
        self.assertIsNone(continuous['quantizers']['k'])
        self.assertIsNone(continuous['mixing'][0][0]['opposite_product_share'])
        self.assertIn(0.03, [r['spread'] for r in result['rate_spreads']])

    def test_each_anchor_must_clear_majority_plus_five_on_each_seed(self):
        for seed in (100, 101):
            for mode, mapping in (('binary', 'pow2_l1'), ('continuous', 'softmax')):
                with self.subTest(seed=seed, arm=(mode, mapping)):
                    cells = dose()
                    choose(cells, seed=seed, mode=mode, mapping=mapping)['audit']['correct'] = 54
                    choose(cells, seed=201 - seed, mode=mode, mapping=mapping)['audit']['correct'] = 99
                    # Accuracy of a non-anchor arm is not checked.
                    choose(cells, seed=seed)['audit']['correct'] = 1
                    result = evaluate(cells)
                    self.assertFalse(result['passed'])
                    self.assertEqual(result['failures'], [dict(gate='accuracy', seed=seed, qk_mode=mode,
                                                              mapping=mapping, correct=54, n=100,
                                                              majority_correct=50, min_correct=55)])

    def test_failing_one_head_is_not_rescued_by_mean_or_other_seed(self):
        cells = dose()
        arm = choose(cells, seed=101, mode='magnitude', mapping='softmax')
        set_count(arm, 'q', pos=640, neg=640, step=1, head=0)  # 16%; site mean 19%
        result = evaluate(cells)
        self.assertEqual(result, evaluate(list(reversed(cells))))
        self.assertFalse(result['passed'])
        self.assertEqual([r['gate'] for r in result['failures']], ['rate_spread', 'event_rate'])
        for f in result['failures']:
            self.assertEqual((f['seed'], f['site'], f['step'], f['head']), (101, 'q', 1, 0))
        self.assertEqual(result['failures'][0]['spread'], 0.04)
        self.assertEqual(result['failures'][1]['numerator'], 1280)

    def test_in_range_rates_can_exceed_spread_by_one_event(self):
        cells = dose()
        set_count(choose(cells), 'embed', pos=2720, neg=0)
        set_count(choose(cells, mode='magnitude'), 'embed', pos=3201, neg=0)
        result = evaluate(cells)
        self.assertFalse(result['passed'])
        failure, = result['failures']
        self.assertEqual(failure['gate'], 'rate_spread')
        self.assertEqual((failure['seed'], failure['site'], failure['step']), (100, 'embed', 0))
        self.assertEqual(failure['max']['numerator'] - failure['min']['numerator'], 481)

    def test_negative_tail_checks_use_raw_counts_in_magnitude_and_signed(self):
        cells = dose()
        set_count(choose(cells, mode='magnitude'), 'k', pos=1600, neg=0)
        set_count(choose(cells), 'q', pos=1560, neg=40)  # raw tail exactly 0.5%, but only 2.5% of events
        result = evaluate(cells)
        self.assertFalse(result['passed'])
        self.assertEqual([(r['qk_mode'], r['gate'], r['numerator'], r['denominator']) for r in result['failures']],
                         [('magnitude', 'negative_event_share', 0, 1600), ('magnitude', 'negative_tail', 0, 8000),
                          ('signed', 'negative_event_share', 40, 1600)])

    def test_signed_exposure_gates_do_not_average_heads_and_expose_zero_counts(self):
        cells = dose()
        arm = choose(cells, seed=101, mapping='max_gap2')
        set_exposure(arm, pairs=1999, pos=1600, neg=399, same=3600, opposite=399, zero_rows=501, step=1, head=1)
        result = evaluate(cells)
        self.assertFalse(result['passed'])
        self.assertEqual([r['gate'] for r in result['failures']],
                         ['coactive_pairs', 'long_zero_score_rows', 'negative_scores', 'opposite_products'])
        self.assertTrue(all((r['seed'], r['step'], r['head']) == (101, 1, 1) for r in result['failures']))

        cells = dose()
        arm = choose(cells)
        set_count(arm, 'q', pos=0, neg=0)
        set_exposure(arm, pairs=0, pos=0, neg=0, same=0, opposite=0, zero_rows=2000)
        result = evaluate(cells)
        self.assertFalse(result['passed'])
        undefined = [r for r in result['failures'] if r.get('reason') == 'zero_denominator']
        self.assertEqual([(r['gate'], r['numerator'], r['denominator'], r['rate']) for r in undefined],
                         [('negative_event_share', 0, 0, None), ('opposite_products', 0, 0, None)])

    def test_no_long_rows_is_a_gate_failure_not_a_malformed_audit(self):
        result = evaluate(dose(length=4))
        self.assertFalse(result['passed'])
        self.assertEqual(len(result['failures']), 2 * 3 * STEPS * HEADS)
        self.assertTrue(all(r['gate'] == 'long_zero_score_rows' and r['denominator'] == 0 for r in result['failures']))

    def test_bad_cell_matrix_parameter_count_and_training_budget_are_rejected(self):
        cells = dose()
        for bad in (cells[:-1], [*cells[:-1], cells[0]], [*cells, cells[0]],
                    [{**cells[0], 'seed': 102}, *cells[1:]], [{**cells[0], 'mapping': 'pow2'}, *cells[1:]],
                    [{**cells[0], 'params': DISCRETE_PARAMETERS - 1}, *cells[1:]],
                    [*cells[:-1], {**cells[-1], 'params': DISCRETE_PARAMETERS}],
                    [{**cells[0], 'completed_steps': EXPECTED_STEPS - 1}, *cells[1:]], tuple(cells)):
            with self.subTest(mutation=len(bad)), self.assertRaises(ValueError):
                evaluate(bad)
        for override in (dict(steps=True), dict(heads=3), dict(valid_n=0), dict(majority_correct=101),
                         dict(discrete_parameters=2 * STEPS * HEADS)):
            with self.subTest(override=override), self.assertRaises(ValueError):
                evaluate(cells, **override)

    def test_bad_audit_shapes_and_count_reconciliations_are_rejected(self):
        def invalidates(mutate):
            cells = dose()
            mutate(cells[0]['audit'])
            with self.assertRaises(ValueError):
                evaluate(cells)

        invalidates(lambda a: a.update(n=VALID_N - 1))
        invalidates(lambda a: a.update(correct=True))
        invalidates(lambda a: a.update(best_epoch=5))
        invalidates(lambda a: a['quantizers']['q'].update(theta=[[0.5, 0.5]]))
        invalidates(lambda a: a['quantizers']['embed']['window'].__setitem__(1, float('inf')))
        invalidates(lambda a: a['quantizers']['deep']['event'].__setitem__(1, 0))
        invalidates(lambda a: a['quantizers']['deep']['denominator'].__setitem__(1, 15999))
        invalidates(lambda a: a['mixing'].update(legal_pairs=[[40000], [40000]]))
        invalidates(lambda a: a['mixing']['score_zero'][0].__setitem__(0, 1))
        invalidates(lambda a: a['mixing']['same_products'][0].__setitem__(0, 1))
        invalidates(lambda a: a['mixing']['legal_product_coordinates'][0].__setitem__(0, 40000))
        invalidates(lambda a: a['mixing']['buckets']['1']['rows'][0].__setitem__(0, 1))
        invalidates(lambda a: a['mixing']['buckets']['1']['context_rms_sum'][0].__setitem__(0, float('nan')))

    def test_cells_must_share_a_validation_mask(self):
        cells = dose()
        arm = choose(cells, mode='continuous', mapping='softmax')
        arm['audit']['mixing']['empty_rows'] = grid(1500)
        with self.assertRaisesRegex(ValueError, 'shared validation split'):
            evaluate(cells)


if __name__ == '__main__':
    unittest.main()
