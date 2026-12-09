"""Synthetic-only tests for PA2 freeze, provenance, and paired initialization."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import random
import unittest
from unittest.mock import patch

import torch
from polarenc.data import DataBundle, DataSplit, MAX_VOCAB_SIZE
from polarenc.runner import order_for_epoch

from polarattn import formal_protocol as pa2
from polarattn import pilot_protocol as pa1, pilot_timing
from polarattn.fixtures import ARMS, arm_id


def bundle(stage='formal'):
    """Tiny in-memory metadata fixture; nothing is loaded from a fitting source."""
    is_pilot = stage == 'pilot'

    def split(start, n):
        tokens = torch.zeros((n, 64), dtype=torch.long, device='cpu')
        tokens[:, 0] = 1 if is_pilot else 2
        return DataSplit(ids=torch.arange(start, start + n, device='cpu'), tokens=tokens, mask=tokens.ne(0),
                         labels=(torch.arange(n, device='cpu') % 3 != 2).long())

    vocab = {'<PAD>': 0, '<UNK>': 1}
    if not is_pilot:
        vocab['synthetic'] = 2
    meta = {'stage': stage, 'source': {'raw_sha256': pa2.OFFICIAL_TRAIN_SHA256}, 'internal_train': {'rows': 65}}
    return DataBundle(train=split(2, 4 if is_pilot else 65), valid=split(80, 3), calibration=split(2, 2),
                      vocab_size=len(vocab), fingerprint=pa2.digest(meta), metadata=meta, vocab=vocab)


def reviewed_artifacts():
    fit = pa1.data_binding(bundle('pilot'))
    device = {'device': 'cuda:0', 'gpu': 'synthetic timed device'}
    runtime = {'protocol': pa1.VERSION, 'device': device, 'environment_sha256': {'uv.lock': 'b' * 64}}
    records = []
    for index, (mode, mapping) in enumerate(ARMS):
        record = {'arm': arm_id(mode, mapping), 'params': 100_032 if mode != 'continuous' else 100_000,
                  'checkpoint_seconds': [.001, .002], 'setup_seconds': .01, 'calibration_seconds': .02,
                  'snapshot_seconds': .01, 'audit_setup_seconds': index * .1, 'audit_finish_seconds': .03}
        for key in ('train', 'validation', 'audit'):
            record[key + '_step_seconds'] = [.01] * 6
            record[key + '_warmup_seconds'] = [.01] * 2
        records.append(record)
    scale = max(1. + (MAX_VOCAB_SIZE - fit['vocab_size']) * 128 / record['params'] for record in records)
    estimate = pilot_timing.estimate_budget(records, pilot_rows=4, valid_rows=3, formal_rows=65,
                                            preparation_seconds=.1, formal_vocab_scale=scale)
    timing = {'kind': pa1.VERSION + ':timing', 'runtime': runtime, 'fit': fit, 'pilot_eligible': True,
              'elapsed_seconds': .2,
              'limits_seconds': {'timing': pa1.TIMING_SECONDS, 'pilot': pa1.PILOT_SECONDS,
                                 'formal_forecast': pa2.FORMAL_SECONDS},
              'profile': {'device': 'cuda:0', 'status': 'complete', 'timing_within_budget': True,
                          'checkpoint_every': pa1.CHECKPOINT_EVERY, 'records': records,
                          'preparation_seconds': .1, 'estimate': estimate}}
    report = {'plan_id': 'a' * 64, 'status': 'selected', 'selected_regularizer': .50,
              'valid_n': 3, 'majority_correct': 2,
              'doses': [{'regularizer': dose, 'cells': 18, 'passed': dose == .50} for dose in pa1.DOSES]}
    return report, timing, runtime


def attach_pilot(report, timing, runtime):
    timing_id = pa2.digest(timing)
    with patch.object(pa2.pilot_review, 'review', return_value={**report, 'timing_id': timing_id}) as review, \
            patch.object(pa2.pilot_protocol, 'runtime_binding', return_value=runtime) as actual_runtime, \
            patch.object(pa2.runner, 'read_json', return_value={**timing, 'timing_id': timing_id}):
        binding = pa2.pilot_binding(Path('pilot'), Path('timing'), torch.device('cuda:0'))
        review.assert_called_once_with(Path('pilot'), Path('timing'))
        actual_runtime.assert_called_once_with(torch.device('cuda:0'))
        return binding


class TestFormalProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_formal_job_fixed_recipe_and_arms(self):
        job = pa2.FormalJob(0, 'signed', 'pow2_l1')
        self.assertEqual((job.regularizer, job.epochs, job.steps, job.width, job.heads, job.max_len,
                          job.ff_width, job.batch_size), (.50, 6, 4, 128, 4, 64, 256, 64))
        for seed in (-1, 10, 100, False, 1., '1'):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, 'formal seed'):
                pa2.FormalJob(seed, 'signed', 'pow2_l1')
        with self.assertRaises(ValueError):
            pa2.FormalJob(9, 'binary', 'softmax')
        with self.assertRaises(TypeError):
            pa2.FormalJob(9, 'binary', 'pow2_l1', regularizer=.2)

    def test_loader_checks_exact_basename_stage_and_official_digest(self):
        data = bundle()
        with patch.object(pa2, 'prepare', return_value=data) as loader:
            for name in ('dev.tsv', 'TRAIN.tsv', 'train.zip', 'dataset'):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'official train.tsv'):
                    pa2.fitting_data(Path(name))
            loader.assert_not_called()
            self.assertIs(pa2.fitting_data(Path('some-dir') / 'train.tsv'), data)
            loader.assert_called_once_with(Path('some-dir') / 'train.tsv', stage='formal')
            loader.return_value = replace(data, metadata={**data.metadata, 'source': {'raw_sha256': '0' * 64}})
            with self.assertRaisesRegex(ValueError, 'official train.tsv bytes'):
                pa2.fitting_data(Path('train.tsv'))

    def test_runtime_source_inventory_binds_same_cli_and_only_prereg_document(self):
        runtime = None
        with patch.object(pa2, 'file_sha256', side_effect=lambda p: pa2.digest(p.as_posix())), \
                patch.object(pa2.runner, 'device_record', return_value={'device': 'cpu'}):
            runtime = pa2.runtime_binding(torch.device('cpu'))
        sources = runtime['source_sha256']
        for filename in ('formal.py', 'formal_audit.py', 'formal_protocol.py', 'formal_state.py', 'analysis.py',
                         'pilot_protocol.py', 'pilot_gate.py', 'pilot_review.py', 'fixtures.py', 'attention.py',
                         'model.py', 'auditing.py', '__init__.py'):
            self.assertIn('PolarAttention/polarattn/' + filename, sources)
        for filename in ('__init__.py', 'runner.py', 'model.py', 'data.py'):
            self.assertIn('PolarEncoder/polarenc/' + filename, sources)
        self.assertEqual([p for p in sources if p.endswith('.md')], ['PolarAttention/Docs/Plans/PA2_正式预注册.md'])
        self.assertEqual(set(runtime['environment_sha256']), {'.python-version', 'pyproject.toml', 'uv.lock'})

    def test_pilot_reproduces_admission_and_timing_only(self):
        report, timing, runtime = reviewed_artifacts()
        binding = attach_pilot(report, timing, runtime)
        estimate = timing['profile']['estimate']
        self.assertEqual(binding['finalized_cells'], 54)
        self.assertEqual(binding['forecast_seconds'], estimate['formal_estimated_seconds'])
        self.assertEqual(binding['projection']['timing_checkpoint_every'], 32)
        self.assertEqual(binding['projection']['formal_checkpoint_every'], 128)
        self.assertEqual(binding['projection']['formal_vocab_cap'], MAX_VOCAB_SIZE)
        self.assertEqual(binding['fit']['formal_train_rows'], 65)
        self.assertEqual(set(binding['fit']['valid']), {'ids', 'mask', 'labels'})
        self.assertEqual(binding['audit_reserve_seconds'], {
            arm: max(5., cost['formal']['audit_seconds']) for arm, cost in estimate['arm_seconds'].items()})
        self.assertEqual(binding, json.loads(pa1.canonical(binding)))

    def test_pilot_rejects_no_admission_or_wrong_timing(self):
        for change in ('earlier_pass', 'missing_cell', 'paused', 'runtime', 'lock', 'zero', 'cap', 'estimates', 'cadence'):
            with self.subTest(change=change), self.assertRaises(ValueError):
                report, timing, runtime = reviewed_artifacts()
                estimates = timing['profile']['estimate']
                if change == 'earlier_pass':
                    report['doses'][0]['passed'] = True
                elif change == 'missing_cell':
                    report['doses'][-1]['cells'] -= 1
                elif change == 'paused':
                    report['status'] = 'paused'
                elif change == 'runtime':
                    runtime = {**runtime, 'device': {**runtime['device'], 'device': 'cuda:1'}}
                elif change == 'lock':
                    runtime = {**runtime, 'environment_sha256': {'uv.lock': 'f' * 64}}
                elif change == 'zero':
                    estimates['formal_estimated_seconds'] = 0
                elif change == 'cap':
                    estimates['formal_estimated_seconds'] = pa2.FORMAL_SECONDS + 1
                elif change == 'estimates':
                    estimates['formal_estimated_seconds'] += 1
                else:
                    timing['profile']['checkpoint_every'] = 128
                attach_pilot(report, timing, runtime)

    def test_pilot_refuses_timing_id_changed_after_review(self):
        report, timing, _ = reviewed_artifacts()
        with patch.object(pa2.pilot_review, 'review', return_value={**report, 'timing_id': pa2.digest(timing)}), \
                patch.object(pa2.runner, 'read_json', return_value={**timing, 'timing_id': 'f' * 64}):
            with self.assertRaisesRegex(ValueError, 'changed after review'):
                pa2.pilot_binding(Path('pilot'), Path('timing'), torch.device('cuda:0'))

    def test_initialization_checks_all_models_and_preserves_rng(self):
        seen = []
        real_model = pa2.FormalJob.model

        def track(job, vocab_size):
            seen.append((job.seed, job.qk_mode, job.mapping))
            return real_model(job, vocab_size)

        cpu_rng, python_rng = torch.get_rng_state(), random.getstate()
        with patch.object(pa2.FormalJob, 'model', new=track):
            binding = pa2.initialization_binding(3)
        self.assertEqual(seen, [(seed, *arm) for seed in range(10) for arm in ARMS])
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng))
        self.assertEqual(random.getstate(), python_rng)
        self.assertEqual(binding['discrete_parameters'] - binding['continuous_parameters'], 32)
        self.assertEqual(len({r['common_sha256'] for r in binding['by_seed'].values()}), 10)
        self.assertEqual(binding, pa2.initialization_binding(3))

        def unpaired(job, vocab_size):
            model = real_model(job, vocab_size)
            if job.mapping == 'max_gap2':
                with torch.no_grad():
                    model.head.bias.add_(1.)
            return model

        with patch.object(pa2.FormalJob, 'model', new=unpaired), self.assertRaisesRegex(ValueError, 'initialization'):
            pa2.initialization_binding(3)
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu_rng))

    def test_plan_has_exact_cells_and_binds_full_training_and_public_commitment(self):
        report, timing, old_runtime = reviewed_artifacts()
        pilot = attach_pilot(report, timing, old_runtime)
        data = bundle()
        runtime = {**old_runtime, 'protocol': pa2.VERSION}
        plan = pa2.build_plan(data, runtime, pilot)
        self.assertEqual(plan, json.loads(pa1.canonical(plan)))
        pa2.validate_plan_identity(plan)
        self.assertEqual(plan['expected_steps'], 12)  # 65 rows: two batches × six epochs
        self.assertEqual((plan['valid_n'], plan['majority_correct']), (3, 2))
        self.assertEqual(plan['active_budget_seconds'], 345_600)
        self.assertEqual(plan['checkpoint_every'], 128)
        self.assertEqual(plan['registry']['raw_sha256'],
                         '54a9c12c77e402fc14d6a66a506f24d999f596b0176eb777c972cccc2f9cc4b0')
        self.assertEqual(plan['registry']['n'], 872)
        self.assertEqual(plan['authorization']['training_endorsement'], 'PA2 training only; lambda=.50')
        self.assertTrue(plan['authorization']['evaluation_requires_separate_authorization'])
        self.assertEqual(plan['fit']['role'], 'formal')
        self.assertNotEqual(plan['fit']['vocab_sha256'], pilot['fit']['vocab_sha256'])
        self.assertEqual(len({c['identity'] for c in plan['cells']}), 90)
        self.assertEqual(plan['orders_sha256']['9'][-1],
                         pa2.digest(data.train.ids[order_for_epoch(65, 9, 5)].tolist()))
        for changed in ('remove', 'reorder', 'new_key', 'bool_seed', 'rehash_mismatch'):
            invalid = deepcopy(plan)
            if changed == 'remove':
                invalid['cells'].pop()
            elif changed == 'reorder':
                invalid['cells'].reverse()
            elif changed == 'new_key':
                invalid['cells'][0]['regularizer'] = .5
            elif changed == 'bool_seed':
                invalid['cells'][0]['seed'] = False
            else:
                invalid['recipe']['regularizer'] = .2
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                pa2.validate_plan_identity(invalid)

    def test_plan_rejects_changed_source_or_stable_split_before_model_setup(self):
        report, timing, runtime = reviewed_artifacts()
        pilot = attach_pilot(report, timing, runtime)
        data = bundle()
        wrong_mask = data.valid.mask.clone()
        wrong_mask[0, 1] = True
        bad_hash = {**data.metadata, 'source': {'raw_sha256': '0' * 64}}
        wrong_runtime = {**runtime, 'environment_sha256': {'uv.lock': '0' * 64}}
        with patch.object(pa2, 'initialization_binding') as init:
            with self.assertRaisesRegex(ValueError, 'official fitting source'):
                pa2.build_plan(replace(data, metadata=bad_hash), runtime, pilot)
            with self.assertRaisesRegex(ValueError, 'stable internal splits'):
                pa2.build_plan(replace(data, valid=replace(data.valid, mask=wrong_mask)), runtime, pilot)
            with self.assertRaisesRegex(ValueError, 'device and environment'):
                pa2.build_plan(data, wrong_runtime, pilot)
            init.assert_not_called()


if __name__ == '__main__':
    unittest.main()
