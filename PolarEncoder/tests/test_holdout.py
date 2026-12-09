"""All archives, TSVs, and formal checkpoints here are synthetic fixtures."""

from argparse import Namespace
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch

from polarenc import data, holdout, pilot, runner


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def tsv(rows):
    return ('sentence\tlabel\r\n' + ''.join(f'{text}\t{label}\r\n' for text, label in rows)).encode()


class FormalFixture:
    def __init__(self, root, *, joint=False, audits_pass=True):
        self.directory = root / 'formal'
        self.directory.mkdir()
        self.sources = root / 'code'
        files = sorted(holdout.required_files(joint))
        for name in files:
            path = self.sources / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f'Synthetic frozen source {name}'.encode())
        with patch.object(pilot, 'ROOT', self.sources):
            hashes = pilot.file_hashes(files)
        train_rows = [(f'word {i}', i % 2) for i in range(24)]
        train_bytes = tsv(train_rows)
        self.train_sha = sha(train_bytes)
        self.train = root / 'train.tsv'
        self.train.write_bytes(train_bytes)
        self.data = data.prepare_fixture(self.train, stage='formal')
        train_text = train_rows[self.data.train.ids[0].item() - 2][0]
        valid_text = train_rows[self.data.valid.ids[0].item() - 2][0]
        self.dev_raw = tsv([(train_text.upper(), 1), (valid_text, 0), (train_text, 0), ('new phrase', 1)])
        self.archive = root / 'fixture.zip'
        with zipfile.ZipFile(self.archive, 'w') as z:
            z.writestr(holdout.DEV_MEMBER, self.dev_raw)
            z.writestr('elsewhere/dev.tsv', b'wrong archive member')
            z.writestr('SST-2/test.tsv', b'fixture tripwire: must not be opened')
        self.archive_sha = sha(self.archive.read_bytes())
        self.environment = {'device': 'cpu', 'deterministic': True, 'fixture': True}
        arms = holdout.JOINT_ARMS if joint else holdout.PE2_ARMS
        self.jobs = [runner.Job(seed=seed, regularizer=.01, embed=embed, deep=deep, epochs=6)
                     for seed in holdout.SEEDS for embed, deep in arms]
        self.plan = {'version': 1, 'stage': 'formal', 'files': hashes, 'environment': self.environment,
                     'data_fingerprint': self.data.fingerprint, 'cells': [asdict(j) for j in self.jobs]}
        self.summary = {'status': 'ready_for_holdout', 'complete_cells': len(self.jobs),
                        'audits_pass': audits_pass, 'checkpoint_sha256': {}}
        self.write_plan()
        for job in self.jobs:
            self.write_checkpoint(job)
        self.write_summary()
        self.args = Namespace(directory=self.directory, train=self.train, archive=self.archive, device='cpu')

    def write_plan(self):
        runner.atomic_json(self.directory / 'plan.json', self.plan)
        self.summary['plan_digest'] = pilot.digest_object(self.plan)

    def write_summary(self):
        runner.atomic_json(self.directory / 'summary.json', self.summary)

    def checkpoint_path(self, job):
        return self.directory / pilot.cell_config(job) / 'resume.pt'

    def write_checkpoint(self, job, *, identity=None, complete=True):
        if identity is None:
            identity = pilot.digest_object({'plan': self.summary['plan_digest'], 'cell': asdict(job)})
        path = self.checkpoint_path(job)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'format': runner.CHECKPOINT_FORMAT, 'complete': complete, 'identity': identity,
                    'best': {'model': {'fake_weight': torch.zeros(1)}}}, path)
        self.summary['checkpoint_sha256'][pilot.cell_config(job)] = sha(path.read_bytes())

    def patch_runner(self, stack):
        for name, value in {'ROOT': self.sources, 'TRAIN_SHA256': self.train_sha,
                            'SOURCE_SHA256': self.archive_sha}.items():
            stack.enter_context(patch.object(holdout, name, value))
        stack.enter_context(patch.object(pilot, 'ROOT', self.sources))
        stack.enter_context(patch.object(holdout, 'configure_device', return_value=torch.device('cpu')))
        stack.enter_context(patch.object(holdout, 'recorded_environment', return_value=dict(self.environment)))
        return stack.enter_context(patch.object(holdout, 'prepare', side_effect=data.prepare_fixture))


def fixed_model(label):
    def predict(tokens, mask):
        assert tokens.shape == mask.shape and mask.any(dim=1).all()
        logits = torch.zeros((len(tokens), 2), device=tokens.device)
        logits[:, label] = 1
        return logits, None
    return predict


class HoldoutTests(unittest.TestCase):
    def fixture(self, **kwargs):
        tmp = Path(self.enter_context(tempfile.TemporaryDirectory())).resolve()
        return FormalFixture(tmp, **kwargs)

    def enter_context(self, manager):
        # unittest.TestCase.enterContext only exists from Python 3.11.
        stack = ExitStack()
        self.addCleanup(stack.close)
        return stack.enter_context(manager)

    def test_rejects_invalid_formal_runs_before_any_archive_access(self):

        for problem, error, pattern, no_train in (
            ('no_plan', FileNotFoundError, 'plan.json', True),
            ('no_summary', FileNotFoundError, 'summary.json', True),
            ('wrong_stage', ValueError, 'formal plan version', True),
            ('short_matrix', ValueError, 'complete 30-cell', True),
            ('duplicate', ValueError, 'Duplicate seed/arm', True),
            ('mixed_lambda', ValueError, 'one regularizer', True),
            ('wrong_config', ValueError, 'Job configuration', True),
            ('not_ready', ValueError, 'ready_for_holdout', True),
            ('bad_plan_digest', ValueError, 'ready_for_holdout', True),
            ('partial_count', ValueError, 'ready_for_holdout', True),
            ('omitted_checkpoint_hash', ValueError, 'one checkpoint SHA-256', True),
            ('omitted_source_hash', ValueError, 'required frozen source', True),
            ('changed_source', ValueError, 'Frozen source hashes differ', True),
            ('moved_environment', ValueError, 'environment differs', True),
            ('changed_data_fingerprint', ValueError, 'data fingerprint differs', False),
            ('missing_checkpoint', FileNotFoundError, 'resume.pt', True),
            ('changed_checkpoint', ValueError, 'checkpoint SHA-256 mismatch', True),
            ('wrong_checkpoint_identity', ValueError, 'Checkpoint identity', True),
            ('incomplete_checkpoint', ValueError, 'Completed training', True),
        ):
            with self.subTest(problem=problem), ExitStack() as stack:
                f = self.fixture()
                prepare = f.patch_runner(stack)
                last_job = f.jobs[-1]  # Fail even if every earlier checkpoint is valid.
                if problem in {'wrong_stage', 'short_matrix', 'duplicate', 'mixed_lambda', 'wrong_config',
                               'omitted_source_hash', 'moved_environment', 'changed_data_fingerprint'}:
                    if problem == 'wrong_stage':
                        f.plan['stage'] = 'pilot'
                    elif problem == 'short_matrix':
                        f.plan['cells'].pop()
                    elif problem == 'duplicate':
                        f.plan['cells'][-1] = f.plan['cells'][0]
                    elif problem == 'mixed_lambda':
                        f.plan['cells'][-1]['regularizer'] = .05
                    elif problem == 'wrong_config':
                        f.plan['cells'][-1]['width'] = 129
                    elif problem == 'omitted_source_hash':
                        del f.plan['files']['PolarEncoder/polarenc/holdout.py']
                    elif problem == 'moved_environment':
                        f.plan['environment'] = {**f.environment, 'fixture': False}
                    else:
                        f.plan['data_fingerprint'] = '0' * 64
                    f.write_plan()
                    if problem == 'changed_data_fingerprint':
                        for job in f.jobs:
                            f.write_checkpoint(job)
                if problem == 'not_ready':
                    f.summary['status'] = 'paused'
                elif problem == 'bad_plan_digest':
                    f.summary['plan_digest'] = '0' * 64
                elif problem == 'partial_count':
                    f.summary['complete_cells'] -= 1
                elif problem == 'omitted_checkpoint_hash':
                    f.summary['checkpoint_sha256'].pop(pilot.cell_config(last_job))
                elif problem == 'changed_source':
                    (f.sources / 'PolarEncoder/polarenc/holdout.py').write_bytes(b'changed code')
                elif problem == 'missing_checkpoint':
                    f.checkpoint_path(last_job).unlink()
                elif problem == 'changed_checkpoint':
                    f.checkpoint_path(last_job).write_bytes(b'changed bytes')
                elif problem == 'wrong_checkpoint_identity':
                    f.write_checkpoint(last_job, identity='unpaired')
                elif problem == 'incomplete_checkpoint':
                    f.write_checkpoint(last_job, complete=False)
                f.write_summary()
                if problem == 'no_plan':
                    (f.directory / 'plan.json').unlink()
                if problem == 'no_summary':
                    (f.directory / 'summary.json').unlink()

                with patch.object(holdout, '_open_dev', side_effect=AssertionError('opened fixture archive')) as opener:
                    with self.assertRaisesRegex(error, pattern):
                        holdout.run(f.args, runner.Stop())
                    opener.assert_not_called()
                self.assertFalse((f.directory / 'holdout').exists())
                if no_train:
                    prepare.assert_not_called()

    def test_archive_digest_checked_before_member_access(self):

        f = self.fixture()
        with ExitStack() as stack:
            f.patch_runner(stack)
            with patch.object(holdout, 'SOURCE_SHA256', '0' * 64), patch.object(holdout.zipfile, 'ZipFile') as zip_class:
                with self.assertRaisesRegex(ValueError, 'Official SST-2 archive SHA-256 mismatch'):
                    holdout._open_dev(f.archive)
                zip_class.assert_not_called()

    def test_pauses_and_resumes_atomic_cells_and_reads_only_exact_dev_member(self):

        f = self.fixture(audits_pass=False)
        with ExitStack() as stack:
            f.patch_runner(stack)
            stop = runner.Stop()
            model_calls = []
            opened = []
            zip_open = zipfile.ZipFile.open

            def watch_member(archive, name, mode='r', *args, **kwargs):
                opened.append(name)
                self.assertEqual((name, mode), (holdout.DEV_MEMBER, 'r'))
                return zip_open(archive, name, mode, *args, **kwargs)

            def interrupt(job, *_):
                model_calls.append(job)
                if len(model_calls) == 2:
                    stop()
                return fixed_model(job.seed % 2)

            stack.enter_context(patch.object(zipfile.ZipFile, 'open', watch_member))
            evaluate = stack.enter_context(patch.object(holdout, 'best_model', side_effect=interrupt))
            first = holdout.run(f.args, stop)
            self.assertEqual((first['status'], first['complete_cells']), ('paused', 1))
            self.assertNotIn('results', first)
            self.assertEqual(first['dev_sha256'], sha(f.dev_raw))
            paths = [f.directory / 'holdout' / pilot.cell_config(j) / 'predictions.json' for j in f.jobs]
            self.assertTrue(paths[0].is_file())
            self.assertFalse(paths[1].exists())
            before = paths[0].read_bytes()
            self.assertEqual(runner.read_json(paths[0])['samples'], [
                {'id': 2, 'prediction': 0, 'correct': False}, {'id': 3, 'prediction': 0, 'correct': True},
                {'id': 4, 'prediction': 0, 'correct': True}, {'id': 5, 'prediction': 0, 'correct': False},
            ])
            stop = runner.Stop()
            evaluate.reset_mock()
            result = holdout.run(f.args, stop)
            self.assertEqual((result['status'], result['complete_cells']), ('complete', 30))
            self.assertEqual(evaluate.call_count, 29)
            self.assertEqual(evaluate.call_args_list[0].args[0], f.jobs[1])
            self.assertEqual(paths[0].read_bytes(), before)
            self.assertEqual(result['overlap']['matched_dev_ids'], [2, 4])
            self.assertEqual(result['overlap']['matched_normalized_texts'], 1)
            self.assertEqual(result['without_overlap_descriptive']['n'], 2)
            self.assertNotIn('ci95_pp', result['without_overlap_descriptive']['pe2']['signed_minus_magnitude'])
            self.assertEqual(result['interpretation']['exposure_audit'], {'pe2': 'insufficient_control'})
            self.assertEqual(result['results']['pe2']['signed_minus_magnitude']['interval_decision'],
                             'approximately_equivalent')
            self.assertEqual(opened, [holdout.DEV_MEMBER, holdout.DEV_MEMBER])
            self.assertEqual(runner.read_json(f.directory / 'holdout' / 'summary.json'), result)
            self.assertEqual(runner.read_json(f.directory / 'summary.json')['status'], 'ready_for_holdout')

            damaged = runner.read_json(paths[1])
            damaged['samples'][0]['correct'] = not damaged['samples'][0]['correct']
            runner.atomic_json(paths[1], damaged)
            with self.assertRaisesRegex(ValueError, 'Saved holdout cell metadata or predictions'):
                holdout.run(f.args, stop)

    def test_joint_matrix_and_overlap_not_defined_by_truncated_tokens(self):

        f = self.fixture(joint=True)
        with ExitStack() as stack:
            f.patch_runner(stack)
            stack.enter_context(patch.object(holdout, 'best_model', return_value=fixed_model(0)))
            result = holdout.run(f.args, runner.Stop())
        self.assertEqual(result['complete_cells'], 50)
        self.assertTrue(result['shared_evidence'])
        self.assertEqual(result['interpretation']['pe3_position_decision'], 'approximately_equivalent')
        self.assertEqual(set(result['results']['correct_by_seed']['0']), {'BB', 'MB', 'SB', 'BS', 'SS'})

        split, overlap = holdout._encode_dev(tsv([('Same first', 0), ('same second', 1)]),
                                              {'same': 2}, 1, {('same', 'first')})
        self.assertEqual(split.tokens.tolist(), [[2], [2]])
        self.assertEqual(overlap['matched_dev_ids'], [2])

    def test_paired_seed_t_interval_and_strict_practical_bounds(self):
        counts = {str(i): {'BB': 60, 'MB': 50 + i, 'SB': 50 + 2 * i, 'BS': 55, 'SS': 75} for i in range(10)}
        result = holdout._analysis(counts, 100, joint=True)
        primary = result['pe2']['signed_minus_magnitude']
        self.assertEqual(primary['differences_pp'], list(range(10)))
        self.assertEqual(primary['mean_pp'], 4.5)
        self.assertAlmostEqual(primary['sample_sd_pp'], 3.0276503540974917)
        self.assertAlmostEqual(primary['ci95_pp'][0], 2.3341494102783162)
        self.assertAlmostEqual(primary['ci95_pp'][1], 6.665850589721684)
        self.assertEqual(primary['interval_decision'], 'practical_advantage')
        self.assertEqual(result['pe3']['interaction']['differences_pp'], list(range(30, 10, -2)))
        self.assertEqual(result['pe3']['interaction']['role'], 'pointwise_auxiliary')
        self.assertNotIn('interval_decision', result['pe3']['interaction'])
        self.assertIsNone(holdout._analysis(counts, 0, joint=False, descriptive=True)['pe2']['signed_minus_magnitude'])

        tests = [(('inconclusive', (.5, 1.)), ('inconclusive', (-1., -.5))),
                 (('inconclusive', (-.5, .4)), ('inconclusive', (-.4, .5))),
                 (('approximately_equivalent', (-.49, .49)), ('practical_advantage', (.51, 2.))),
                 (('reverse_advantage', (-2., -.51)), ('inconclusive', (-.51, .51)))]
        for pair in tests:
            for decision, ci in pair:
                with self.subTest(ci=ci):
                    self.assertEqual(holdout.practical_decision(ci), decision)


if __name__ == '__main__':
    unittest.main()
