"""PE8F acceptance uses only synthetic tensors; no formal run or real inputs."""
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import torch

from polarenc import runner
from polarenc import source_domain_formal as formal
from polarenc.data import DataBundle, DataSplit


def _auth(**kw):
    return dict(revision='pe8f-test-r1', approval_sha256='a' * 64, prepared_digest='b' * 64,
                panel_commitment_sha256='c' * 64, holdout_protocol_sha256='d' * 64,
                max_active_seconds=100) | kw


def _args(root, **kw):
    return Namespace(**(dict(directory=root / 'out', prepared=root / 'prepared', device='cpu') | kw))


def _history():
    return [dict(epoch=e, train_steps=formal.SIZES['train'] // formal.BATCH_SIZE, train_samples=formal.SIZES['train'],
                 lr=3e-4, valid=dict(n=formal.SIZES['valid'], correct=2, nll=.75))
            for e in range(1, formal.EPOCHS + 1)]


def _record():
    history = _history()
    return dict(complete=True, next_batch=0, epoch=formal.EPOCHS, history=history,
                completed_steps=formal.EPOCHS * history[0]['train_steps'], best=dict(epoch=1, **history[0]['valid']))


def _bundle(domain, *, train=4, valid=4, calibration=2):
    def split(n, start):
        labels = torch.arange(n) % 2
        tokens = torch.full((n, 3), 2 if domain == 'sst2' else 3)
        mask = torch.ones_like(tokens, dtype=torch.bool)
        if domain == 'sst2':
            tokens[:, -1], mask[:, -1] = 0, False
        return DataSplit(torch.arange(start, start + n), tokens, mask, labels)

    vocab = {'<pad>': 0, '<unk>': 1, 'fake-a': 2, 'fake-b': 3}
    return DataBundle(split(train, 0), split(valid, train), split(calibration, train + valid),
                      len(vocab), formal.digest_object(domain), {'synthetic_domain': domain}, vocab)


def _audit_row(denom, rate=.2):
    event = round(denom * rate)
    site = {'steps': [dict(rate=event / denom, event=event, denominator=denom, pos=event // 2, neg=event - event // 2)]}
    return dict(params=10, correct=3, n=4, sites=dict(embed=dict(site, mode='signed'), deep=dict(site, mode='binary')))


class FormalContractTests(TestCase):
    def test_production_recipe_rotation_and_earliest_tie(self):
        arms = (('sst2', 'MB'), ('sst2', 'SB'), ('amazon', 'MB'), ('amazon', 'SB'))
        order = list(formal._order())
        self.assertEqual(len(set(order)), 40)
        for seed in range(10):
            k = seed % 4
            self.assertEqual(order[seed*4:seed*4+4], [(seed, *x) for x in arms[k:] + arms[:k]])
            mb, sb = (formal._job(seed, arm) for arm in ('MB', 'SB'))
            self.assertEqual((mb.embed, sb.embed, mb.deep, sb.deep), ('magnitude', 'signed', 'binary', 'binary'))
            self.assertEqual((mb.epochs, mb.batch_size, mb.regularizer), (6, 64, .20))
        self.assertEqual(formal.SIZES, {'train': 40000, 'valid': 4000, 'calibration': 768})
        record = _record()
        self.assertEqual((record['completed_steps'], formal._completed_budget(record)[0]['epoch']), (3750, 1))
        record['best']['epoch'] = 2
        with self.assertRaisesRegex(ValueError, 'ties earliest'):
            formal._completed_budget(record)
        record['best']['epoch'] = 1
        record['history'][-1]['train_steps'] += 1
        with self.assertRaisesRegex(ValueError, 'epoch history'):
            formal._completed_budget(record)
        self.assertIn('PolarEncoder/Docs/Plans/PE8F_完整训练冻结方案.md', formal.FORMAL_FILES)
        for name in ('data', 'runner', 'source_domain_prepare', 'source_domain_gate'):
            self.assertIn(f'PolarEncoder/polarenc/{name}.py', formal.FORMAL_FILES)

    def test_admission_and_output_isolation_fail_before_creating_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = _args(root)
            missing = [_auth() | {} for _ in _auth()]
            for auth, key in zip(missing, _auth(), strict=True):
                auth.pop(key)
            for auth in [None, *missing, _auth(revision='../x'), _auth(extra='no'),
                         _auth(max_active_seconds=True), _auth(max_active_seconds=float('nan')),
                         _auth(prepared_digest='F'*64)]:
                with self.subTest(auth=auth), self.assertRaises(ValueError):
                    formal.train_matrix(args, runner.Stop(), authorization=auth)
            for kw in (dict(panel_path=root/'opaque'), dict(train=root/'raw'), dict(minutes=0),
                       dict(resume=1), dict(prepared=args.directory/'nested')):
                with self.subTest(kw=kw), self.assertRaises(ValueError):
                    formal.train_matrix(_args(root, **kw), runner.Stop(), authorization=_auth())
            self.assertFalse(args.directory.exists())
            runner.atomic_json(args.directory / 'plan.json', {'stage': 'pe8-source-domain-pilot'})
            with self.assertRaisesRegex(ValueError, 'old stage'):
                formal.train_matrix(args, runner.Stop(), authorization=_auth())
            self.assertFalse((args.directory / '.writer.lock').exists())

    def test_time_slice_budget_user_stop_and_hard_stop_are_distinct(self):
        with TemporaryDirectory() as tmp:
            args = _args(Path(tmp), minutes=.01)
            now = [50.]

            def elapsed(_opts, _auth, _jobs, stopped):
                now[0] += 1
                self.assertTrue(stopped())
                return None

            auth = _auth(max_active_seconds=2)
            with mock.patch.object(formal.time, 'monotonic', side_effect=lambda: now[0]), \
                    mock.patch.object(formal, '_make_plan', side_effect=elapsed) as work:
                stop = runner.Stop()
                stop()
                self.assertEqual(formal.train_matrix(args, stop, authorization=auth)['status'], 'paused_user_requested')
                self.assertEqual(formal.train_matrix(args, runner.Stop(), authorization=auth)['status'], 'paused_time_slice')
                self.assertEqual(formal.train_matrix(args, runner.Stop(), authorization=auth)['status'], 'paused_budget_exhausted')
                args.resume = True
                self.assertEqual(formal.train_matrix(args, runner.Stop(), authorization=auth)['status'], 'paused_budget_exhausted')
                self.assertEqual(work.call_count, 2)
                with self.assertRaisesRegex(ValueError, 'different authorization'):
                    formal.train_matrix(args, runner.Stop(), authorization=_auth(max_active_seconds=3))
                runner.atomic_json(args.directory / 'active-session.json', {})
                with self.assertRaisesRegex(ValueError, 'Unclean formal exit'):
                    formal.train_matrix(args, runner.Stop(), authorization=auth)
                self.assertEqual(work.call_count, 2)

    def test_cross_domain_denominators_are_descriptive_not_a_matching_requirement(self):
        records = {formal._name(0, d, a): {'audit': {state: _audit_row(100 if d == 'sst2' else 200,
                                                                     .17 if d == 'sst2' else .23)
                                                   for state in ('best', 'final')}}
                   for d, a in formal.CELLS}
        pair = formal._paired(0, records)
        self.assertTrue(pair['best']['passes'] and pair['final']['passes'])
        row = pair['best']['cross_domain_ranges']['embed']['MB'][0]
        self.assertEqual((row['min_rate'], row['max_rate']), (.17, .23))
        self.assertEqual([row['by_domain'][d]['denominator'] for d in formal.DOMAINS], [100, 200])
        records[formal._name(0, 'sst2', 'SB')]['audit']['final'] = _audit_row(100, .22)
        best = records[formal._name(0, 'sst2', 'SB')]['audit']['best']
        best.update(correct=2200, n=4000)
        self.assertTrue(formal._paired(0, records)['selected_accuracy']['sst2']['SB']['passes'])
        best['correct'] = 2199
        pair = formal._paired(0, records)
        self.assertTrue(pair['best']['passes'])
        self.assertFalse(pair['selected_accuracy']['sst2']['SB']['passes'])
        self.assertFalse(pair['final']['within_domain']['sst2']['passes'])
        self.assertTrue(pair['final']['within_domain']['amazon']['passes'])

    def test_actual_best_and_final_replay_without_running_optimizer(self):
        # Represent optimizer effects by manually changing tensors; run only real audit forwards.
        data = _bundle('sst2')
        job = formal._CPUJob(seed=1, regularizer=.20, embed='signed', width=4, heads=2, ff_width=8,
                             max_len=3, epochs=2, batch_size=2)
        device = torch.device('cpu')
        model = formal._raw_model(job, data.vocab_size)
        calibration = runner._plain(model.calibrate(data.calibration.tokens, data.calibration.mask, job.batch_size))
        snapshots, val = [], []
        with torch.no_grad():
            for _ in range(2):
                model.token_embedding.weight[2].add_(.05)
                model.head.weight.add_(.05)
                snapshots.append({k: t.clone() for k, t in model.state_dict().items()})
                val.append(runner.validation(model, data.valid, job.batch_size, device))
        with mock.patch.multiple(formal, EPOCHS=2, BATCH_SIZE=2, SIZES={'train': 4, 'valid': 4, 'calibration': 2}):
            record = _record()
            for row, metrics in zip(record['history'], val, strict=True):
                row['valid'] = metrics
            epoch = max(range(2), key=lambda i: (val[i]['correct'], -i))
            params = sum(p.numel() for p in model.parameters())
            record.update(best=dict(epoch=epoch+1, model=snapshots[epoch], **val[epoch]), model=snapshots[1],
                          calibration=calibration, params=params)
            report = formal._audit_cell(record, job, data, {'params': params}, device, lambda: False)
            self.assertEqual((report['best']['epoch'], report['final']['epoch']), (epoch+1, 2))
            for label in ('best', 'final'):
                self.assertEqual(report[label]['sites']['embed']['steps'][0]['denominator'], 32)
            record['history'][-1]['valid']['nll'] += 1
            with self.assertRaisesRegex((ValueError, AssertionError), 'ties earliest|final internal validation'):
                formal._audit_cell(record, job, data, {'params': params}, device, lambda: False)


class FormalSyntheticMatrix(TestCase):
    def test_real_runner_exact_resume_on_one_tiny_synthetic_seed(self):
        def equal(a, b):
            self.assertIs(type(a), type(b))
            if isinstance(a, torch.Tensor):
                self.assertTrue(torch.equal(a, b))
            elif isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for k in a:
                    equal(a[k], b[k])
            elif isinstance(a, (tuple, list)):
                self.assertEqual(len(a), len(b))
                for x, y in zip(a, b, strict=True):
                    equal(x, y)
            else:
                self.assertEqual(a, b)

        sizes = dict(train=4, valid=4, calibration=2)
        sources = {d: _bundle(d, **sizes) for d in formal.DOMAINS}
        files = dict.fromkeys(formal.FORMAL_FILES, '2' * 64)
        prep = dict(vocab_size=4, stage='pe8-formal-inputs', files=files)
        signal, auth = runner.Stop(), _auth()
        train = runner.train
        calls = []

        def small_job(seed, arm):
            return formal._CPUJob(seed, .20, formal.ARMS[arm], epochs=2, batch_size=2,
                                  width=8, heads=2, ff_width=16, max_len=3)

        def interrupt_first(*args, **kwargs):
            kwargs['emit'] = lambda *a, **k: None
            first = not calls
            calls.append(args[2])
            if first:
                outcome = train(*args, max_new_steps=1, **kwargs)
                signal()
                return outcome
            return train(*args, **kwargs)

        with TemporaryDirectory() as tmp, \
                mock.patch.multiple(formal, EPOCHS=2, BATCH_SIZE=2, SIZES=sizes, SEEDS=(0,)), \
                mock.patch.object(formal, '_job', side_effect=small_job), \
                mock.patch.object(formal, 'file_hashes', return_value=files), \
                mock.patch.object(formal, '_prepare_inputs', return_value=(sources, prep, auth['prepared_digest'])), \
                mock.patch.object(runner, 'train', side_effect=interrupt_first):
            args = _args(Path(tmp))
            first = formal.train_matrix(args, signal, authorization=auth)
            self.assertEqual(first['status'], 'paused_user_requested')
            cell = args.directory / 'seed-00/sst2/MB'
            identity = formal.digest_object({'plan': first['plan_digest'], 'cell': 'seed-00/sst2/MB'})
            pending = runner.read_checkpoint(cell, identity)
            self.assertEqual((pending['epoch'], pending['next_batch'], pending['completed_steps']), (0, 1, 1))
            full = formal.train_matrix(args, runner.Stop(), authorization=auth)
            self.assertEqual((full['status'], full['complete_cells']), ('internal_training_complete', 4))
            self.assertEqual(len(calls), 5)
            for d, a in formal.CELLS:
                saved = runner.read_json(args.directory / f'seed-00/{d}/{a}/audit.json')['audit']
                self.assertEqual(saved['completed_steps'], 4)
                self.assertEqual(saved['final']['epoch'], 2)
                self.assertEqual(saved['best']['n'], sizes['valid'])
                self.assertEqual(saved['final']['n'], sizes['valid'])
            control = Path(tmp) / 'control'
            self.assertEqual(train(small_job(0, 'MB'), sources['sst2'], control, 'control', torch.device('cpu'),
                                   emit=lambda *a, **k: None), 'complete')
            reference = runner.read_checkpoint(control, 'control', complete=True)
            resumed = runner.read_checkpoint(cell, identity, complete=True)
            for field in ('complete', 'epoch', 'next_batch', 'completed_steps', 'calibration', 'params',
                          'model', 'best', 'optimizer', 'rng', 'accumulator'):
                with self.subTest(field=field):
                    equal(reference[field], resumed[field])
            history = lambda row: [{k: v for k, v in h.items() if k != 'elapsed_seconds'} for h in row['history']]
            equal(history(reference), history(resumed))

    def test_all_40_rotating_cells_and_pause_resume_with_no_real_training(self):
        with TemporaryDirectory() as tmp:
            args = _args(Path(tmp))
            probe = args.prepared / 'immutable-marker.json'
            runner.atomic_json(probe, dict(synthetic=True))
            frozen_bytes = probe.read_bytes()
            auth, signal = _auth(), runner.Stop()
            files = dict.fromkeys(formal.FORMAL_FILES, '1'*64)
            sources = {d: _bundle(d) for d in formal.DOMAINS}
            prep = dict(vocab_size=4, stage='pe8-formal-inputs', files=dict(files))
            calls = []

            def prepared(path, digest, stopped):
                self.assertEqual((path, digest), (args.prepared.resolve(), auth['prepared_digest']))
                self.assertFalse(stopped())
                return sources, prep, digest

            def simulated_train(job, data, directory, identity, device, **kw):
                name = directory.relative_to(args.directory).as_posix()
                calls.append(name)
                domain = name.split('/')[1]
                self.assertIs(data, sources[domain])
                self.assertTrue(callable(kw['on_checkpoint']))
                paused = len(calls) == 1
                if paused:
                    record = dict(complete=False, epoch=0, next_batch=1, completed_steps=1,
                                  history=[], accumulator=dict(steps=1, samples=2))
                else:
                    if len(calls) == 2:
                        record = runner.read_checkpoint(directory, identity)
                        self.assertEqual((record['epoch'], record['next_batch'], record['completed_steps']), (0, 1, 1))
                    record = _record()
                record.update(identity=identity, format=runner.CHECKPOINT_FORMAT)
                runner.atomic_file(directory / 'resume.pt', lambda handle: torch.save(record, handle))
                kw['on_checkpoint']()
                if paused:
                    signal()
                return 'paused' if paused else 'complete'

            def simulated_audit(record, job, data, matching, device, stopped):
                formal._completed_budget(record)
                self.assertGreater(matching['params'], 0)
                metrics = _audit_row(100 if data is sources['sst2'] else 200)
                return {'best': metrics, 'final': metrics}

            tiny_job = lambda seed, arm: formal._CPUJob(seed=seed, regularizer=.20, embed=formal.ARMS[arm],
                                                        width=4, heads=2, ff_width=8, max_len=3, epochs=2, batch_size=2)
            with mock.patch.multiple(formal, EPOCHS=2, BATCH_SIZE=2, SIZES={'train': 4, 'valid': 4, 'calibration': 2}), \
                    mock.patch.object(formal, '_job', side_effect=tiny_job), \
                    mock.patch.object(formal, 'file_hashes', return_value=files), \
                    mock.patch.object(formal, 'recorded_environment', return_value={'fixture': 'cpu'}), \
                    mock.patch.object(formal, '_prepare_inputs', side_effect=prepared), \
                    mock.patch.object(formal, '_audit_cell', side_effect=simulated_audit) as audits, \
                    mock.patch.object(runner, 'train', side_effect=simulated_train):
                first = formal.train_matrix(args, signal, authorization=auth)
                self.assertEqual((first['status'], first['complete_cells']), ('paused_user_requested', 0))
                self.assertEqual(calls, ['seed-00/sst2/MB'])
                runner.request_pause(args.directory)
                report = formal.train_matrix(args, runner.Stop(), authorization=auth)
                self.assertEqual(report['status'], 'paused_user_requested')
                self.assertEqual(len(calls), 1)
                args.resume = True
                full = formal.train_matrix(args, runner.Stop(), authorization=auth)
                self.assertEqual((full['status'], full['complete_cells']), ('internal_training_complete', 40))
                self.assertEqual(full['plan_digest'], first['plan_digest'])
                self.assertTrue(full['selected_rate_exposure_passes'])
                self.assertTrue(full['selected_accuracy_readable'])
                self.assertFalse(full['external_evaluation_performed'])
                self.assertEqual(formal.train_matrix(args, runner.Stop(), authorization=auth), full)
                self.assertEqual(audits.call_count, 40)
            plan = runner.read_json(args.directory / 'plan.json')
            self.assertEqual(plan['order'], calls[1:])
            self.assertEqual(len(plan['matching']), 10)
            for row in plan['matching'].values():
                digests = row['initial_parameter_digests']
                self.assertEqual((len(digests), len(set(digests.values())), len(row['order_sha256'])), (4, 1, 2))
            self.assertEqual(len(set(plan['matching']['0']['initial_parameter_digests'].values()) |
                                 set(plan['matching']['1']['initial_parameter_digests'].values())), 2)
            self.assertEqual(set(full['checkpoint_sha256']), set(plan['order']))
            self.assertEqual(set(full['audit_digest']), set(plan['order']))
            self.assertFalse((args.directory / 'active-session.json').exists())
            self.assertEqual(probe.read_bytes(), frozen_bytes)
            self.assertEqual(set(args.prepared.iterdir()), {probe})
