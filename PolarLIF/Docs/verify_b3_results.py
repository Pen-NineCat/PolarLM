"""Independently check B3 paired intervals and exposure decisions from local statistics.

Does not load models, SHD archives, or any official test samples. Run from the
repository root after the relevant stages. Use --pilot-only while formal runs
are incomplete.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _interval(diffs):
    _check(len(diffs) == 10, 'expected ten seed-level pairs')
    mean = statistics.mean(diffs)
    radius = 2.2621571628540993 * statistics.stdev(diffs) / math.sqrt(10)
    return {'mean': mean, 'ci95': [mean - radius, mean + radius]}


def _replay(root):
    out = root / 'replay'
    sums = _read(out / 'replay-summary.json')
    contrasts = {'delta_split_pp': [], 'delta_common_pp': []}
    for seed in range(10):
        path = out / f'seed{seed}.json'
        _check(_digest(path) == sums['seed_sha256'][str(seed)], f'replay seed {seed} hash')
        closed = _read(path)['raw']['closed']
        on, mid, d0 = (closed['on'], closed['mid']['readout'], closed['d0']['readout'])
        _check(all(row['samples'] == 1225 for row in (on, mid, d0)), 'replay sample count')
        contrasts['delta_split_pp'].append(100 * (on['correct'] - mid['correct']) / 1225)
        contrasts['delta_common_pp'].append(100 * (mid['correct'] - d0['correct']) / 1225)
    for key, values in contrasts.items():
        result = _interval(values)
        _check(result == {k: sums[key][k] for k in result}, f'{key} paired interval')
        print(f'{key}: {result}')


def _exposure(location, row):
    path = location / 'validation-gate.json'
    _check(_digest(path) == row['audit_sha256'], f'{location.name} audit hash')
    payload = _read(path)
    audit = payload['audit']
    _check(payload['identity']['seed'] == row['seed'] and audit['correct'] == row['val_correct']
           and audit['count'] == 1225, f'{location.name} validation identity')
    by_sign = {}
    for name in ('negative', 'positive'):
        sign = audit['signs'][name]
        counts, covered = [], []
        for i, channel in enumerate(sign['channels']):
            n = channel['events']
            _check(channel['channel'] == i and channel['positions'] == 1225 * 139
                   and 0 <= channel['saturated'] <= n, f'{location.name} channel counts')
            counts.append(n)
            qualifies = n >= 128 and channel['g']['q90_minus_q10'] >= 0.5 and 5 * channel['saturated'] <= n
            _check(qualifies == channel['meets_channel_criteria'], f'{location.name} channel verdict')
            if qualifies:
                covered.append(n)
        n, k = sum(counts), sum(covered)
        _check(len(counts) == 128 and n == sign['pooled']['events'] and k == sign['covered_events']
               and len(covered) == sign['passing_channels'], f'{location.name} aggregate counts')
        passed = n > 0 and 5 * k >= 4 * n
        _check(passed == sign['passed'], f'{location.name} sign-specific decision')
        by_sign[name] = {'passed': passed, 'coverage': k / n if n else None, 'channels': len(covered)}
    _check(all(v['passed'] for v in by_sign.values()) == audit['passed'] == row['passed'],
           f'{location.name} exposure decision')
    print(f'{location.name}: {by_sign}')


def _magnitude(root, pilot_only):
    out = root / 'magnitude'
    pilot = _read(out / 'pilot-decision.json')
    _exposure(out / 'pilot/magnitude_calibrated_gain4_seed100', pilot)
    if pilot_only:
        return
    complete_path = out / 'formal-complete.json'
    complete = _read(complete_path)
    rows = complete['records']
    _check([row['seed'] for row in rows] == list(range(10)) and pilot['passed'], 'formal stage gate')
    for row in rows:
        _exposure(out / 'formal' / f'magnitude_calibrated_gain4_seed{row["seed"]}', row)
    test = _read(out / 'test-summary.json')
    _check(test['formal_complete_sha256'] == _digest(complete_path) and test['count'] == 2264,
           'official results bound to completed validation audit')
    _check([row['seed'] for row in test['per_seed']] == list(range(10)), 'official seed set')
    diffs = []
    for trial, validated in zip(test['per_seed'], rows, strict=True):
        score = trial['correct']
        _check(all(type(n) is int and 0 <= n <= 2264 for n in score.values()), 'official integer counts')
        path = out / 'formal' / f'magnitude_calibrated_gain4_seed{trial["seed"]}' / 'test.json'
        record = _read(path)
        _check(record['result']['count'] == 2264 and record['result']['status'] == 'complete'
               and record['result']['accuracy'] == score['magnitude_calibrated'] / 2264
               and trial['gate_passed'] == validated['passed'], 'official score alignment')
        diffs.append((score['polarity'] - score['magnitude_calibrated']) / 2264 * 100)
    result = _interval(diffs)
    _check(result == test['primary_polarity_minus_calibrated_pp'], 'official paired interval')
    _check(complete['all_passed'] == all(r['passed'] for r in rows) == test['all_passed'],
           'all-seed exposure indicator')
    print(f'primary_polarity_minus_calibrated_pp: {result}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/shd-b3'))
    parser.add_argument('--pilot-only', action='store_true')
    args = parser.parse_args()
    _replay(args.root)
    _magnitude(args.root, args.pilot_only)


if __name__ == '__main__':
    main()
