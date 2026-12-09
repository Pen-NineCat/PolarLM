"""PE8X verification tests use only temporary synthetic producer artifacts."""
from argparse import Namespace
from contextlib import contextmanager, ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import torch

from polarenc import runner
from polarenc import source_domain_formal as formal
from polarenc import source_domain_sst2_gate as gate
from polarenc import source_domain_verify as verify
from polarenc.data import DataBundle, DataSplit
from polarenc.source_domain_prepare import FILES as PREPARED_FILES


def _bundle(domain, sizes):
    n_tokens = 2 if domain == 'sst2' else 3
    splits = {}
    for name, n in sizes.items():
        labels = torch.arange(n) % 2
        tokens = (2 + labels[:, None]).repeat(1, 3)
        tokens[:, n_tokens:] = 0
        splits[name] = DataSplit(torch.arange(n), tokens, tokens != 0, labels)
    vocab = {'<pad>': 0, '<unk>': 1, 'fake-a': 2, 'fake-b': 3}
    return DataBundle(**splits, vocab_size=len(vocab), fingerprint='synthetic', metadata={}, vocab=vocab)


class FrozenContractTests(unittest.TestCase):
    def test_production_constants_match_frozen_specs_and_source_pins(self):
        self.assertEqual(set(verify._FORMAL_FILES), set(formal.FORMAL_FILES))
        self.assertEqual(set(verify._PREPARED_FILES), set(PREPARED_FILES))
        self.assertEqual(verify._SIZES, {'train': 40000, 'valid': 4000, 'calibration': 768})
        self.assertEqual(verify._settings()['steps_per_cell'], 3750)
        self.assertEqual(list(verify._cells()), list(formal._order()))
        self.assertEqual(len(set(verify._cells())), 40)
        expected = dict(gate.training_binding(), authority_ref='synthetic contract only')
        self.assertEqual(verify._authorization(expected, verify._source_pins(), None), gate.authorize(expected))
        self.assertEqual(verify._TARGET_COMMITMENT, formal.digest_object(gate.TARGET))

    def test_exact_gate_cutoffs_and_cross_domain_denominators(self):
        def pair(n, event, mode):
            rows = lambda neg: [dict(denominator=n, event=event, rate=event / n, pos=event - neg, neg=neg)] * 4
            sites = dict(embed=dict(steps=rows(event // 2), mode=mode), deep=dict(steps=rows(0), mode='binary'))
            return dict(params=1, n=4000, correct=2200, sites=sites)

        states = {'sst2': {'MB': pair(10000, 1700, 'magnitude'), 'SB': pair(10000, 2000, 'signed')},
                  'amazon': {'MB': pair(20000, 4600, 'magnitude'), 'SB': pair(20000, 4200, 'signed')}}
        rows = {d: {a: dict(best=row, final=row) for a, row in arms.items()} for d, arms in states.items()}
        result = verify._gates(rows)
        self.assertTrue(result['best']['passes'])
        self.assertTrue(result['selected_accuracy']['sst2']['SB']['passes'])
        self.assertEqual(result['best']['cross_domain_ranges']['deep']['MB'][0]['max_rate'], .23)
        rows['sst2']['SB']['best']['correct'] = 2199
        rows['sst2']['SB']['best']['sites']['embed']['steps'][0].update(event=2001, rate=.2001, pos=1952, neg=49)
        result = verify._gates(rows)
        self.assertFalse(result['selected_accuracy']['sst2']['SB']['passes'])
        self.assertTrue(result['best']['within_domain']['amazon']['passes'])
        self.assertIn('dual-tail exposure insufficient', result['best']['within_domain']['sst2']['issues'][0])
        self.assertIn('max activity gap', result['best']['within_domain']['sst2']['issues'][1])


class SyntheticMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        cls.run_dir = root / 'out'
        cls.approval_path = root / 'approval.json'
        sizes = {'train': 4, 'valid': 4, 'calibration': 2}
        sources = {d: _bundle(d, sizes) for d in formal.DOMAINS}
        pins = verify._source_pins()
        prep = dict(vocab_size=4, stage='pe8-formal-inputs', version=1, encoded_cache_sha256='b' * 64,
                    files={k: pins[k] for k in PREPARED_FILES},
                    training_splits={d: {'splits': {split: dict(rows=n, label_counts={'0': n // 2, '1': n // 2},
                                                               valid_tokens=int(getattr(bundle, split).mask.sum()))
                                                       for split, n in sizes.items()}}
                                     for d, bundle in sources.items()})
        prepared_digest = formal.digest_object(prep)
        stack.enter_context(mock.patch.multiple(verify, _SIZES=sizes, _BATCH=2, _EPOCHS=2, _VOCAB_SIZE=4,
                                                _PREPARED=prepared_digest, _WIDTH=4, _FF_WIDTH=8, _MAX_LEN=3,
                                                _HEADS=2, _SLOTS=2))
        stack.enter_context(mock.patch.object(gate, 'PREPARED', prepared_digest))
        approval = dict(gate.training_binding(), authority_ref='synthetic isolated fixture')
        auth = gate.authorize(approval)
        cls.approval_sha = auth['approval_sha256']
        runner.atomic_json(cls.approval_path, approval)
        train = runner.train

        def tiny_job(seed, arm):
            return formal._CPUJob(seed=seed, regularizer=.20, embed=formal.ARMS[arm], epochs=2, batch_size=2,
                                  steps=2, width=4, max_len=3, heads=2, ff_width=8)

        def quiet_train(*args, **kwargs):
            return train(*args, emit=lambda *a, **k: None, **kwargs)

        fake_metadata = dict(device='cuda:0', threads=1, precision='fp32', deterministic=True,
                             tf32_matmul=False, tf32_cudnn=False, cublas_workspace=':4096:8')
        with mock.patch.multiple(formal, EPOCHS=2, BATCH_SIZE=2, SIZES=sizes), \
                mock.patch.object(formal, '_job', side_effect=tiny_job), \
                mock.patch.object(formal, 'recorded_environment', return_value=fake_metadata), \
                mock.patch.object(formal, '_prepare_inputs', return_value=(sources, prep, prepared_digest)), \
                mock.patch.object(runner, 'configure_device', return_value=torch.device('cpu')), \
                mock.patch.object(runner, 'train', side_effect=quiet_train):
            args = Namespace(directory=cls.run_dir, prepared=root / 'unopened-prepared', device='cpu')
            cls.producer = formal.train_matrix(args, runner.Stop(), authorization=auth)
        cls.name = 'seed-00/sst2/MB'

    def read(self, relative):
        return runner.read_json(self.run_dir / relative)

    @contextmanager
    def edits(self, *files):
        paths = [self.run_dir / p for p in files]
        saved = [p.read_bytes() for p in paths]
        try:
            yield paths
        finally:
            for path, data in zip(paths, saved, strict=True):
                path.write_bytes(data)

    @contextmanager
    def edit_checkpoint(self, edit):
        with self.edits(f'{self.name}/resume.pt', f'{self.name}/audit.json', 'summary.json') as paths:
            checkpoint, audit_path, summary_path = paths
            record = torch.load(checkpoint, map_location='cpu', weights_only=True)
            edit(record)
            torch.save(record, checkpoint)
            with checkpoint.open('rb') as stream:
                digest = verify._file_hash(stream)
            audit, summary = (runner.read_json(p) for p in (audit_path, summary_path))
            audit['checkpoint_sha256'] = summary['checkpoint_sha256'][self.name] = digest
            runner.atomic_json(audit_path, audit)
            runner.atomic_json(summary_path, summary)
            yield

    @contextmanager
    def edit_audit(self, edit):
        with self.edits(f'{self.name}/audit.json', 'summary.json') as (audit_path, summary_path):
            saved, summary = (runner.read_json(p) for p in (audit_path, summary_path))
            edit(saved['audit'])
            saved['audit_digest'] = summary['audit_digest'][self.name] = formal.digest_object(saved['audit'])
            runner.atomic_json(audit_path, saved)
            runner.atomic_json(summary_path, summary)
            yield

    def check(self, **kwargs):
        return verify.verify_run(self.run_dir, self.approval_path, **kwargs)

    def test_40_cells_and_cli_are_read_only_and_internal_only(self):
        def snapshot():
            return {p.relative_to(self.run_dir): (p.stat().st_size, p.stat().st_mtime_ns)
                    for p in self.run_dir.rglob('*') if p.is_file()}

        before = snapshot()
        with mock.patch.object(runner, 'train', side_effect=AssertionError('no training')), \
                mock.patch.object(formal, '_prepare_inputs', side_effect=AssertionError('no data')), \
                mock.patch.object(formal, 'audit_model', side_effect=AssertionError('no inference')):
            result = self.check(expected_approval_sha256=self.approval_sha)
            stdout = StringIO()
            with redirect_stdout(stdout):
                verify.main(['--directory', str(self.run_dir), '--approval', str(self.approval_path),
                             '--expected-approval-sha256', self.approval_sha])
        self.assertEqual(json.loads(stdout.getvalue()), result)
        self.assertEqual(before, snapshot())
        self.assertEqual((result['verified_cells'], result['updates_per_cell'], result['total_updates']), (40, 4, 160))
        self.assertFalse(result['external_evaluation_performed'])
        self.assertEqual(result['scope'], 'internal-validation-only')
        self.assertEqual(result['selected_rate_exposure_passes'], self.producer['selected_rate_exposure_passes'])
        self.assertEqual(result['selected_accuracy_readable'], self.producer['selected_accuracy_readable'])
        self.assertEqual(len(result['by_seed']), 10)
        for seed, domain, arm in formal._order():
            audit = self.read(f'seed-{seed:02d}/{domain}/{arm}/audit.json')['audit']
            self.assertEqual(result['by_seed'][str(seed)][domain][arm], {
                label: {k: audit[label][k] for k in ('epoch', 'correct', 'n')} for label in ('best', 'final')})
        self.assertTrue(any(not gate['final']['sst2']['passes'] for gate in result['gates_by_seed'].values()))

    def test_preflight_rejects_wrong_approval_unclean_state_and_rollback(self):
        with self.assertRaisesRegex(verify.VerificationError, 'independently supplied'):
            self.check(expected_approval_sha256='a' * 64)
        marker = self.run_dir / 'active-session.json'
        runner.atomic_json(marker, {})
        try:
            with mock.patch.object(verify, '_source_pins') as pins, self.assertRaisesRegex(verify.VerificationError, 'unclean'):
                self.check()
            pins.assert_not_called()
        finally:
            marker.unlink()
        with self.edits('clock.json') as (path,):
            runner.atomic_json(path, {'active_seconds': 0.})
            with self.assertRaisesRegex(verify.VerificationError, 'rolled-back'):
                self.check()
        with self.edits('authorization.json') as (path,):
            runner.atomic_json(path, {'revision': 'different'})
            with self.assertRaisesRegex(verify.VerificationError, 'run authorization'):
                self.check()

    def test_wrong_plan_pins_and_rebound_matching_are_rejected(self):
        with self.edits('plan.json') as (plan_path,):
            plan = runner.read_json(plan_path)
            plan['files']['uv.lock'] = 'a' * 64
            runner.atomic_json(plan_path, plan)
            with self.assertRaisesRegex(verify.VerificationError, 'plan files'):
                self.check()
        with self.edits('plan.json', 'summary.json') as (plan_path, summary_path):
            plan, summary = (runner.read_json(path) for path in (plan_path, summary_path))
            plan['matching']['0']['order_sha256'][0] = 'a' * 64
            summary['plan_digest'] = formal.digest_object(plan)
            runner.atomic_json(plan_path, plan)
            runner.atomic_json(summary_path, summary)
            with self.assertRaisesRegex(verify.VerificationError, 'matching topology'):
                self.check()

    def test_hashes_and_checkpoint_are_independently_checked(self):
        with self.edits(f'{self.name}/resume.pt') as (path,):
            with path.open('ab') as stream:
                stream.write(b'tamper')
            with self.assertRaisesRegex(verify.VerificationError, 'checkpoint byte SHA-256'):
                self.check()
        with self.edits(f'{self.name}/audit.json') as (path,):
            saved = runner.read_json(path)
            saved['audit']['completed_steps'] = 1
            runner.atomic_json(path, saved)
            with self.assertRaisesRegex(verify.VerificationError, 'audit identity or hash'):
                self.check()
        with self.edit_checkpoint(lambda cp: cp.update(identity='f' * 64)):
            with self.assertRaisesRegex(verify.VerificationError, 'checkpoint identity'):
                self.check()
        with self.edit_checkpoint(lambda cp: cp['optimizer']['state'][0]['step'].fill_(1)):
            with self.assertRaisesRegex(verify.VerificationError, 'AdamW update count'):
                self.check()

    def test_rehashed_artifacts_cannot_hide_history_selection_or_denominator(self):
        def tie(cp):
            for row in cp['history']:
                row['valid'].update(correct=4, nll=.5)
            cp['best'].update(epoch=2, correct=4, nll=.5)

        with self.edit_checkpoint(tie):
            with self.assertRaisesRegex(verify.VerificationError, 'ties earliest'):
                self.check()
        with self.edit_checkpoint(lambda cp: cp['history'][1].update(train_steps=1)):
            with self.assertRaisesRegex(verify.VerificationError, 'epoch history update budget'):
                self.check()
        with self.edit_audit(lambda audit: audit['final'].update(epoch=1)):
            with self.assertRaisesRegex(verify.VerificationError, 'final audit epoch'):
                self.check()
        with self.edit_audit(lambda audit: audit['best']['sites']['embed']['steps'][0].update(denominator=1)):
            with self.assertRaisesRegex(verify.VerificationError, 'audit slot denominator'):
                self.check()
        with self.edit_audit(lambda audit: audit['best']['sites']['embed']['steps'][0].update(rate=.99)):
            with self.assertRaisesRegex(verify.VerificationError, 'audit slot denominator, rates and counts'):
                self.check()

    def test_run_level_gate_flags_are_recomputed(self):
        with self.edits('summary.json') as (path,):
            result = runner.read_json(path)
            result['selected_accuracy_readable'] = not result['selected_accuracy_readable']
            runner.atomic_json(path, result)
            with self.assertRaisesRegex(verify.VerificationError, 'summary selected accuracy gate'):
                self.check()


if __name__ == '__main__':
    unittest.main()
