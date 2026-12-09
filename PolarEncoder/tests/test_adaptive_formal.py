"""Synthetic-only PE9 formal orchestration tests; no experiment archive is opened."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import torch

from polarenc import adaptive_formal as f
from polarenc.adaptive_probe import _fixtures
from polarenc.adaptive_probe_model import AdaptiveProbeJob
from polarenc.runner import Job, Stop, atomic_json, configure_device, read_json, request_pause


def _approval(**overrides):
    return dict(revision='pe9-r1', panel_commitment_sha256='1' * 64, holdout_protocol_sha256='2' * 64,
                authorization_sha256='3' * 64, source_plan_digest=f.SOURCE_DIGEST, smoke_plan_digest=f.SMOKE_DIGEST,
                max_active_seconds=100) | overrides


def _args(root, **overrides):
    return dict(directory=root / 'out', source=root / 'source', smoke=root / 'smoke', train=root / 'train.tsv',
                device='cpu') | overrides


class TestFormalAdmission(TestCase):
    def test_invalid_authorization_or_extra_paths_fail_before_opening_output(self):
        with TemporaryDirectory() as name:
            args = _args(Path(name))
            invalid = [None, _approval(labels_path='secret'), _approval(panel_commitment_sha256='X' * 64),
                       _approval(revision='../panel'), _approval(max_active_seconds=True),
                       _approval(max_active_seconds=float('inf')), _approval(source_plan_digest='a' * 64)]
            for approval in invalid:
                with self.subTest(approval=approval), self.assertRaises(ValueError):
                    f.train_matrix(args, Stop(), authorization=approval)
            for extra in ('holdout', 'holdout_path', 'panel', 'labels'):
                with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, 'accepts only'):
                    f.train_matrix(dict(args, **{extra: 'opaque'}), Stop(), authorization=_approval())
            self.assertFalse(args['directory'].exists())

    def test_preflight_pause_cannot_replace_authorization_and_crash_fails_closed(self):
        with TemporaryDirectory() as name:
            args = _args(Path(name))
            stop = Stop()
            stop()
            with mock.patch.object(f, '_prepare_plan', side_effect=AssertionError('preflight called')):
                report = f.train_matrix(args, stop, authorization=_approval())
                self.assertEqual(report['status'], 'paused_user_requested')
                self.assertEqual(report['complete_cells'], 0)
                with self.assertRaisesRegex(ValueError, 'different authorization'):
                    f.train_matrix(args, Stop(), authorization=_approval(max_active_seconds=101))
                atomic_json(args['directory'] / 'active-session.json', {})
                with self.assertRaisesRegex(ValueError, 'Unclean'):
                    f.train_matrix(dict(args, resume=True), Stop(), authorization=_approval())

    def test_distinguishes_time_slice_from_total_exhaustion(self):
        with TemporaryDirectory() as name:
            args = _args(Path(name), minutes=.01)
            now = [0.]

            def pretend_preflight(opts, auth, stopped):
                now[0] += 1
                self.assertTrue(stopped())
                return None

            with mock.patch.object(f.time, 'monotonic', side_effect=lambda: now[0]), \
                    mock.patch.object(f, '_prepare_plan', side_effect=pretend_preflight) as preflight:
                self.assertEqual(f.train_matrix(args, Stop(), authorization=_approval(max_active_seconds=2))['status'],
                                 'paused_time_slice')
                result = f.train_matrix(args, Stop(), authorization=_approval(max_active_seconds=2))
                self.assertEqual(result['status'], 'paused_budget_exhausted')
                result = f.train_matrix(dict(args, resume=True), Stop(), authorization=_approval(max_active_seconds=2))
                self.assertEqual(result['status'], 'paused_budget_exhausted')
                self.assertEqual(preflight.call_count, 2)

    def test_schedule_and_best_selection_ties(self):
        order = list(f._order())
        self.assertEqual(len(order), 40)
        self.assertEqual(len(set(order)), 40)
        self.assertEqual(order[:8], list(zip([0] * 4, f.ADAPTIVE_ARMS)) +
                         list(zip([1] * 4, ('FA', 'US', 'UA', 'FS'))))
        self.assertEqual(order[-4:], list(zip([9] * 4, ('FA', 'US', 'UA', 'FS'))))
        hist = [dict(epoch=e, train_steps=948, train_samples=60612, lr=3e-4, valid=dict(n=6737, correct=2, nll=1.))
                for e in range(1, 7)]
        record = dict(complete=True, epoch=6, next_batch=0, completed_steps=5688, history=hist,
                      best=dict(epoch=1, correct=2, n=6737))
        self.assertEqual(f._completed_budget(record, 6737, 60612)[0]['epoch'], 1)
        record['best']['epoch'] = 2
        with self.assertRaisesRegex(ValueError, 'ties earliest'):
            f._completed_budget(record, 6737, 60612)

    def test_smoke_v2_gate_is_scoped_and_rejects_changed_artifacts(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            files = dict.fromkeys(f.SHARED_SMOKE_FILES, 'a' * 64)
            environment = {'device': 'synthetic'}
            plan = dict(stage='pe9-adaptive-smoke', files=files, environment=environment, provenance={})
            digest = f.digest_object(plan)
            atomic_json(root / 'plan.json', plan)
            cells = (*f.ADAPTIVE_ARMS, 'UA-control')
            rows = {a: dict(identity=f.digest_object({'plan': digest, 'cell': a}), steps=4, params=f.PARAMS[a[0]],
                            pad_zero=True, window_unchanged=True, checkpoint_sha256='a' * 64,
                            changed_prefix=dict.fromkeys(f.PREFIX_PARAMETER_NAMES, a.startswith('U'))) for a in cells}
            pause = dict(plan_digest=digest, completed_steps=1, next_batch_zero_based=1, identity=rows['UA']['identity'])
            preflight = dict.fromkeys(('analytic_vjp', 'frozen_PE4_forward_identical', 'raw_codes_identical',
                                       'same_representation_logits_identical'), True)
            preflight['suffix_sha256'] = 'b' * 64
            replay = dict.fromkeys(('accumulator', 'best', 'calibration', 'complete', 'completed_steps', 'epoch',
                                    'history_excluding_timing', 'model', 'next_batch', 'optimizer', 'params', 'rng'), True)
            summary = dict(status='smoke_complete', plan_digest=digest, expected=list(cells),
                           completed=['FS', 'FA', 'US', 'UA-control', 'UA'], results=rows, resume_check=replay, proof=pause)
            for filename, content in [('summary.json', summary), ('preflight.json', preflight), ('forced-pause.json', pause)]:
                atomic_json(root / filename, content)
            pins = {k: f._sha_file(root / k) for k in f.SMOKE_PINS}
            approval = _approval(smoke_plan_digest=digest)
            with mock.patch.object(f, 'SMOKE_PINS', pins):
                get = lambda **kw: f._smoke_inputs(root, approval, kw.get('environment', environment), kw.get('files', files))
                self.assertEqual(get()['scope'], 'current model and shared runner only')
                self.assertEqual(get(files=files | {'unrelated_formal.py': 'changed'})['shared_files'], files)
                with self.assertRaisesRegex(ValueError, 'same runtime'):
                    get(environment={'device': 'different'})
                with self.assertRaisesRegex(ValueError, 'shared runner'):
                    get(files=files | {f.SHARED_SMOKE_FILES[-1]: 'b' * 64})
                summary['status'] = 'paused'
                atomic_json(root / 'summary.json', summary)
                with self.assertRaisesRegex(ValueError, 'artifact changed'):
                    get()


class TestFormalSyntheticMatrix(TestCase):
    def test_pause_resume_real_shared_runner_and_audit_all_four_arms(self):
        device = configure_device('cpu')
        data, _ = _fixtures(19)
        source_job = Job(seed=0, regularizer=.2, embed='signed', deep='binary', epochs=6,
                         width=8, ff_width=16, max_len=12, heads=2)
        torch.manual_seed(38)
        source = source_job.model(data.vocab_size)
        source.embed.quantizer.set_calibration(torch.full((4,), .3), torch.full((4,), .8))
        prefix = {k: source.state_dict()[k].clone() for k in f.PREFIX_STATE_NAMES}
        fixtures = {0: (source_job, prefix)}
        ref = AdaptiveProbeJob(source_job, prefix, 'US', 4200).model(data.vocab_size)
        params = {'U': sum(p.numel() for p in ref.parameters())}
        params['F'] = params['U'] - sum(prefix[k].numel() for k in f.PREFIX_PARAMETER_NAMES)
        stop_first = Stop()
        use_runner = f.train
        called = []

        def interrupted(*args, **kwargs):
            called.append(args[2].name)
            if not args[2].joinpath('resume.pt').exists() and len(called) == 1:
                result = use_runner(*args, max_new_steps=1, **kwargs)
                stop_first()
                return result
            return use_runner(*args, **kwargs)

        def inputs(opts, auth, stopped):
            order = list(f._order())
            plan = dict(stage=f.STAGE, authorization=auth, order=[f._name(s, a) for s, a in order],
                        cells={f._name(s, a): dict(source_seed=s, arm=a, seed=4200 + s) for s, a in order},
                        source=dict(cells={'0': dict(best_correct=10)}),
                        matching={'0': dict(initial_suffix_sha256=f._tensor_digest(
                                              f._pair_jobs(0, fixtures[0], data.vocab_size)['FS'].suffix_state),
                                            order_sha256=f._order_digests(len(data.train.labels), 4200))})
            return plan, data, fixtures, device

        with TemporaryDirectory() as name, \
                mock.patch.multiple(f, SOURCE_SEEDS=(0,), PARAMS=params, EPOCHS=2, BATCH_SIZE=8, BATCHES=4, TRAIN_ROWS=32), \
                mock.patch.object(f, '_prepare_plan', side_effect=inputs), mock.patch.object(f, 'train', side_effect=interrupted):
            args = _args(Path(name))
            root = args['directory']
            approval = _approval()
            first = f.train_matrix(args, stop_first, authorization=approval)
            self.assertEqual((first['status'], first['complete_cells']), ('paused_user_requested', 0))
            cp = torch.load(root / 'seed-00' / 'FS' / 'resume.pt', weights_only=True)
            self.assertEqual((cp['epoch'], cp['completed_steps'], cp['next_batch']), (0, 1, 1))
            self.assertEqual(called, ['FS'])
            request_pause(root)
            self.assertEqual(f.train_matrix(args, Stop(), authorization=approval)['status'], 'paused_user_requested')
            self.assertEqual(called, ['FS'])
            full = f.train_matrix(dict(args, resume=True), Stop(), authorization=approval)
            self.assertEqual((full['status'], full['complete_cells']), ('internal_training_complete', 4))
            self.assertEqual(full['plan_digest'], first['plan_digest'])
            self.assertIs(full['external_evaluation_performed'], False)
            self.assertEqual(called, ['FS', 'FS', 'FA', 'US', 'UA'])
            controls = read_json(root / 'seed-00' / 'preflight.json')['audit']
            self.assertTrue(controls['same_representation_logits_identical'])
            self.assertEqual(len(controls['order_sha256']), 2)
            for arm in f.ADAPTIVE_ARMS:
                row = read_json(root / 'seed-00' / arm / 'audit.json')['audit']
                self.assertEqual(row['steps'], 8)
                self.assertEqual(row['final']['epoch'], 2)
                for model in (row['best'], row['final']):
                    self.assertEqual(model['n'], 16)
                    self.assertTrue(model['windows_unchanged'] and model['pad_zero'])
                    self.assertEqual(set(model['changed_prefix'].values()), {arm.startswith('U')})
                    self.assertEqual(model['counts']['denominator_per_slot'], model['counts']['valid_tokens'] * 8)
            self.assertEqual(f.train_matrix(args, Stop(), authorization=approval), full)

    def test_pair_report_zero_base_is_undefined_and_raw_counts_survive(self):
        def counts(pos, neg, denom=100):
            entry = dict(rates=[(pos + neg) / denom], pos=[pos], neg=[neg])
            return dict(denominator_per_slot=denom, sites={'embed': entry, 'deep': entry})

        data = {'FS': counts(0, 0), 'US': counts(15, 5), 'FA': counts(10, 10), 'UA': counts(10, 10)}
        row = f._paired_rates(data)
        self.assertIsNone(row['pairs']['embed']['US/FS']['rate_ratio'][0])
        self.assertEqual(row['pairs']['embed']['US/FS']['rate_delta'], [.2])
        self.assertFalse(row['passes'])
        self.assertEqual(data['FS']['sites']['embed']['pos'], [0])
