import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from polarattn.fixtures import ARMS, arm_id
from polarattn.formal_audit import summarize_audits, verify_seal
from polarattn.formal_protocol import VERSION
from polarattn.pilot_protocol import digest, file_sha256

STEPS, HEADS, WIDTH = 2, 2, 8
N, PARAMS, UPDATES = 10, 1000, 54


def _plan():
    cells = [{'seed': seed, 'qk_mode': mode, 'mapping': mapping, 'arm': arm_id(mode, mapping)}
             for seed in range(10) for mode, mapping in ARMS]
    body = {'kind': VERSION + ':formal', 'recipe': {'steps': STEPS, 'heads': HEADS, 'width': WIDTH, 'epochs': 6},
            'initialization': {'discrete_parameters': PARAMS}, 'expected_steps': UPDATES, 'valid_n': N, 'cells': cells}
    plan_id = digest(body)
    return {**body, 'plan_id': plan_id, 'cells': [{**c, 'identity': digest({'plan_id': plan_id, **c})} for c in cells]}


def _grid(x):
    return [[x] * HEADS for _ in range(STEPS)]


def _audit(mode, length):
    signed, discrete = mode == 'signed', mode != 'continuous'
    channels = WIDTH // HEADS
    rows, pairs = N * length, N * length**2
    active = max(rows, pairs // 20)
    neg = active // 5 if signed else 0
    raw = dict(legal_pairs=pairs, legal_product_coordinates=pairs * channels, score_pos=active - neg, score_neg=neg,
               score_zero=pairs - active, valid_rows=rows, empty_rows=N * (32 - length), zero_score_rows=0,
               coactive_pairs=active if discrete else None, coactive_products=2 * active if discrete else None,
               same_products=2 * active - neg if signed else None, opposite_products=neg if signed else None)
    mixing = {k: _grid(v) if v is not None else None for k, v in raw.items()}
    mixing['buckets'] = {}
    for key, low, high in (('1', 1, 1), ('2-7', 2, 7), ('8-31', 8, 31), ('32+', 32, 32)):
        count = rows if low <= length <= high else 0
        bucket = dict(rows=count, zero_score_rows=0, nonzero_weight_rows=count, l1_sum=float(count), cancellation_sum=0.,
                      max_abs_weight_sum=float(count), context_rms_sum=0., abs_weight_entropy_sum=0.)
        mixing['buckets'][key] = {k: _grid(v) for k, v in bucket.items()}
    quantizers = {}
    for site in ('embed', 'deep', 'q', 'k'):
        qk = site in ('q', 'k')
        if qk and not discrete:
            quantizers[site] = None
            continue
        den = rows * (channels if qk else WIDTH)
        raw = dict(pos=den // 10 if qk and mode != 'binary' else den // 5, neg=den // 10,
                   event=den // 5, near_pos=0, near_neg=0, tie_pos=0, tie_neg=0, denominator=den,
                   theta=.5, window=.25)
        quantizers[site] = {k: _grid(v) if qk else [v] * STEPS for k, v in raw.items()}
    # Deliberately no better than majority even for the two PA1 learning anchors.
    return dict(n=N, correct=0, best_epoch=6, quantizers=quantizers, mixing=mixing)


def _records(plan, length=20):
    return [{k: cell[k] for k in ('seed', 'qk_mode', 'mapping')}
            | dict(params=PARAMS - (2 * STEPS * HEADS if cell['qk_mode'] == 'continuous' else 0), completed_steps=UPDATES,
                   audit=_audit(cell['qk_mode'], length)) for cell in plan['cells']]


def _tails(cell, site, pos, neg, *, step=0, head=0):
    q = cell['audit']['quantizers'][site]
    qk = site in ('q', 'k')
    event = pos + neg if qk and cell['qk_mode'] != 'binary' else pos
    for k, value in (('pos', pos), ('neg', neg), ('event', event)):
        if qk:
            q[k][step][head] = value
        else:
            q[k][step] = value


def _file(path, body, key):
    envelope = {**body, key: digest(body)}
    path.write_text(json.dumps(envelope, indent=2), encoding='utf-8')
    return envelope


class TestFormalAudits(unittest.TestCase):
    def setUp(self):
        self.plan = _plan()
        self.raw = _records(self.plan)

    def test_rates_at_exact_boundaries_are_descriptive_without_learning_gate(self):
        _tails(self.raw[0], 'q', 16, 144)  # 90% negative share
        _tails(self.raw[0], 'k', 144, 16)  # 10% negative share
        _tails(self.raw[0], 'embed', 272, 0)  # 17% event rate and 3 pp spread
        _tails(self.raw[0], 'deep', 368, 0)  # 23% event rate and 3 pp spread
        _tails(self.raw[8], 'embed', 0, 0)  # report, but do not gate continuous rates
        before = copy.deepcopy(self.raw)
        result = summarize_audits(list(reversed(self.raw)), self.plan)
        self.assertTrue(result['exposure_passed'], result['failures'])
        self.assertEqual(result, summarize_audits(self.raw, self.plan))
        self.assertEqual(before, self.raw)
        self.assertEqual(len(result['cells']), 90)
        self.assertEqual(len(result['rate_spreads']), 10 * (2 * STEPS + 2 * STEPS * HEADS))
        self.assertEqual({(r['correct'], r['n'], r['best_epoch']) for r in result['cells']}, {(0, N, 6)})
        self.assertEqual(result['cells'][0]['quantizers']['q'][0][0]['negative_event_share'], .9)
        self.assertEqual(result['cells'][0]['mixing'][0][0]['negative_score_rate'], .01)
        self.assertEqual(result['cells'][8]['quantizers']['embed'][0]['event_rate'], 0.)
        self.assertIsNone(result['cells'][8]['quantizers']['q'])
        json.dumps(result, allow_nan=False)

    def test_single_slot_head_violation_and_discrete_spread_from_one_extra_event(self):
        _tails(self.raw[-9], 'q', 64, 64, step=1, head=1)  # 16%, other heads/seeds are fine
        _tails(self.raw[0], 'embed', 272, 0)
        _tails(self.raw[1], 'embed', 321, 0)  # both rates in range, spread 49/1600 > 3 pp
        result = summarize_audits(self.raw, self.plan)
        self.assertFalse(result['exposure_passed'])
        spreads = [f for f in result['failures'] if f['gate'] == 'rate_spread']
        self.assertEqual([(f['seed'], f['site'], f['step'], f.get('head')) for f in spreads],
                         [(0, 'embed', 0, None), (9, 'q', 1, 1)])
        self.assertEqual(spreads[0]['max']['numerator'] - spreads[0]['min']['numerator'], 49)
        violation, = [f for f in result['failures'] if f['gate'] == 'event_rate']
        self.assertEqual((violation['seed'], violation['step'], violation['head']), (9, 1, 1))
        self.assertEqual((violation['numerator'], violation['denominator']), (128, 800))

    def test_signed_failures_are_not_averaged_and_tail_failure_uses_raw_magnitude_counts(self):
        mix = self.raw[-9]['audit']['mixing']
        pos, neg, zero_rows = 160, 39, 51
        for key, value in dict(score_pos=pos, score_neg=neg, score_zero=4000 - pos - neg, coactive_pairs=199,
                               coactive_products=399, same_products=360, opposite_products=39,
                               zero_score_rows=zero_rows).items():
            mix[key][1][0] = value
        bucket = mix['buckets']['8-31']
        bucket['zero_score_rows'][1][0] = zero_rows
        bucket['nonzero_weight_rows'][1][0] = 200 - zero_rows
        _tails(self.raw[3], 'k', 160, 0)
        failures = summarize_audits(self.raw, self.plan)['failures']
        self.assertEqual([f['gate'] for f in failures if f['seed'] == 0], ['negative_event_share', 'negative_tail'])
        signed = [f for f in failures if f['seed'] == 9]
        self.assertEqual([f['gate'] for f in signed],
                         ['coactive_pairs', 'long_zero_score_rows', 'negative_scores', 'opposite_products'])
        self.assertTrue(all((f['step'], f['head']) == (1, 0) for f in signed))

    def test_missing_long_row_denominator_remains_a_descriptive_failure(self):
        result = summarize_audits(_records(self.plan, length=4), self.plan)
        self.assertFalse(result['exposure_passed'])
        self.assertEqual(len(result['failures']), 10 * 3 * STEPS * HEADS)
        self.assertTrue(all(f['gate'] == 'long_zero_score_rows' and f['denominator'] == 0 and f['rate'] is None
                            and f['reason'] == 'zero_denominator' for f in result['failures']))

    def test_missing_duplicate_bad_budget_and_inconsistent_audits_raise(self):
        for raw in (self.raw[:-1], [*self.raw[:-1], self.raw[0]],
                    [{**self.raw[0], 'seed': True}, *self.raw[1:]],
                    [{**self.raw[0], 'completed_steps': UPDATES - 1}, *self.raw[1:]],
                    [*self.raw[:-1], {**self.raw[-1], 'params': PARAMS}]):
            with self.assertRaises(ValueError):
                summarize_audits(raw, self.plan)
        for mutate in (
                lambda a: a.update(n=N - 1), lambda a: a.update(correct=True), lambda a: a.update(best_epoch=7),
                lambda a: a['quantizers']['q'].update(denominator=[[800]]),
                lambda a: a['quantizers']['deep']['event'].__setitem__(0, 0),
                lambda a: a['quantizers']['embed']['window'].__setitem__(0, float('inf')),
                lambda a: a['mixing']['score_zero'][0].__setitem__(0, 0),
                lambda a: a['mixing']['same_products'][0].__setitem__(1, 0),
                lambda a: a['mixing'].update(empty_rows=_grid(0))):
            raw = copy.deepcopy(self.raw)
            mutate(raw[0]['audit'])
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                summarize_audits(raw, self.plan)
        with self.assertRaisesRegex(ValueError, 'ordered PA2 matrix'):
            summarize_audits(self.raw, {**self.plan, 'cells': self.plan['cells'][:-1]})


class TestFormalSeal(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.seal_path = self.directory / 'training_seal.json'
        self.plan = _plan()
        raw = _records(self.plan, length=4)  # inadequate exposure does not block a verified seal
        certs = []
        for cell, row in zip(self.plan['cells'], raw, strict=True):
            path = self.directory / 'cells' / str(cell['seed']) / cell['arm']
            path.mkdir(parents=True)
            checkpoint = path / 'resume.pt'
            # Deliberately not a serialized model. Only the training runner opens these.
            checkpoint.write_bytes(cell['identity'].encode('ascii'))
            sha = file_sha256(checkpoint)
            audit_path = path / 'audit.json'
            _file(audit_path, {'identity': cell['identity'], 'checkpoint_sha256': sha, 'audit': row['audit']}, 'sha256')
            certs.append({**cell, 'checkpoint_sha256': sha, 'audit_sha256': file_sha256(audit_path),
                          'params': row['params'], 'completed_steps': row['completed_steps'],
                          'n': N, 'correct': 0, 'best_epoch': 6, 'last_epoch': 6, 'peak_alloc_bytes': 0})
        self.body = {'plan_id': self.plan['plan_id'], 'certificates': certs, 'result': summarize_audits(raw, self.plan)}
        self.seal = _file(self.seal_path, self.body, 'seal_id')
        self.first = self.directory / 'cells' / '0' / certs[0]['arm']

    def _reseal(self):
        return _file(self.seal_path, self.body, 'seal_id')

    def test_verifies_all_artifacts_read_only_even_when_exposure_fails(self):
        cert = self.first / 'certificate.json'
        _file(cert, self.body['certificates'][0], 'sha256')
        with patch('torch.load', side_effect=AssertionError('checkpoint was deserialized')), \
                patch.object(Path, 'write_text', side_effect=AssertionError('seal verification wrote text')), \
                patch.object(Path, 'write_bytes', side_effect=AssertionError('seal verification wrote bytes')):
            result = verify_seal(self.directory, self.plan)
        self.assertEqual(result, self.seal)
        self.assertFalse(result['result']['exposure_passed'])

    def test_rejects_missing_or_changed_file_bytes(self):
        for name, pattern in (('resume.pt', 'checkpoint SHA-256'), ('audit.json', 'audit SHA-256')):
            path = self.first / name
            previous = path.read_bytes()
            with self.subTest(name=name):
                path.unlink()
                with self.assertRaisesRegex(ValueError, 'missing sealed artifact'):
                    verify_seal(self.directory, self.plan)
                path.write_bytes(previous + b'\n')
                with self.assertRaisesRegex(ValueError, pattern):
                    verify_seal(self.directory, self.plan)
            path.write_bytes(previous)

    def test_rejects_rehashed_identity_and_certificate_mismatches(self):
        audit_path = self.first / 'audit.json'
        record = json.loads(audit_path.read_text(encoding='utf-8'))
        record.pop('sha256')
        record['identity'] = self.plan['cells'][1]['identity']
        _file(audit_path, record, 'sha256')
        cert = self.body['certificates'][0]
        cert['audit_sha256'] = file_sha256(audit_path)
        self._reseal()
        with self.assertRaisesRegex(ValueError, 'audit identity or checkpoint binding'):
            verify_seal(self.directory, self.plan)

        record['identity'] = self.plan['cells'][0]['identity']
        _file(audit_path, record, 'sha256')
        cert['audit_sha256'] = file_sha256(audit_path)
        cert['correct'] = 1
        self._reseal()
        with self.assertRaisesRegex(ValueError, 'certificate correct disagrees'):
            verify_seal(self.directory, self.plan)
        _file(self.first / 'certificate.json', {**cert, 'correct': 0}, 'sha256')
        with self.assertRaisesRegex(ValueError, 'certificate differs'):
            verify_seal(self.directory, self.plan)

    def test_rejects_rehashed_audit_with_invalid_digest_or_counts(self):
        path = self.first / 'audit.json'
        payload = json.loads(path.read_text(encoding='utf-8'))
        payload['audit']['quantizers']['k']['event'][0][0] = 0
        cert = self.body['certificates'][0]
        path.write_text(json.dumps(payload), encoding='utf-8')  # byte hash matches, inner digest does not
        cert['audit_sha256'] = file_sha256(path)
        self._reseal()
        with self.assertRaisesRegex(ValueError, 'sha256 digest mismatch'):
            verify_seal(self.directory, self.plan)
        payload.pop('sha256')
        _file(path, payload, 'sha256')
        cert['audit_sha256'] = file_sha256(path)
        self._reseal()
        with self.assertRaisesRegex(ValueError, 'event count disagrees with raw tails'):
            verify_seal(self.directory, self.plan)

    def test_rejects_rehashed_summary_plan_and_wrong_certificate_order(self):
        self.body['result']['exposure_passed'] = True
        self._reseal()
        with self.assertRaisesRegex(ValueError, 'recomputed audit summary differs'):
            verify_seal(self.directory, self.plan)
        with self.assertRaisesRegex(ValueError, 'canonical plan digest'):
            verify_seal(self.directory, {**self.plan, 'valid_n': N + 1})

        certs = self.body['certificates']
        certs[0], certs[1] = certs[1], certs[0]
        self._reseal()
        with self.assertRaisesRegex(ValueError, 'certificate identity or order'):
            verify_seal(self.directory, self.plan)
        certs.pop()
        self._reseal()
        with self.assertRaisesRegex(ValueError, 'wrong number of certificates'):
            verify_seal(self.directory, self.plan)

    def test_rejects_wrong_seal_digest_and_duplicate_keys(self):
        content = self.seal_path.read_text(encoding='utf-8')
        self.seal_path.write_text(content.replace(self.seal['seal_id'], '0' * 64), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'seal_id digest mismatch'):
            verify_seal(self.directory, self.plan)
        self.seal_path.write_text('{"plan_id":"duplicate",' + content[1:], encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
            verify_seal(self.directory, self.plan)


if __name__ == '__main__':
    unittest.main()
