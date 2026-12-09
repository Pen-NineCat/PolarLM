"""Pure and mocked PA1 timing tests; no dataset file, model update, or CUDA work."""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from polarattn import pilot_timing as timing
from polarattn.fixtures import ARMS, arm_id


def _record(arm, *, train=2., val=3., audit=4., measured_aux=True):
    return {
        'arm': arm_id(*arm), 'params': 1000,
        'setup_seconds': .5 if measured_aux else 0.,
        'calibration_seconds': 10. if measured_aux else 0.,
        'snapshot_seconds': .4 if measured_aux else 0.,
        'audit_setup_seconds': 2. if measured_aux else 0.,
        'audit_finish_seconds': 1. if measured_aux else 0.,
        'train_warmup_seconds': [train + 2. if measured_aux else train, train],
        'validation_warmup_seconds': [val, val],
        'audit_warmup_seconds': [audit + 1. if measured_aux else audit, audit],
        'train_step_seconds': [train] + [train * .5] * 5,
        'validation_step_seconds': [val * .5] * 5 + [val],
        'audit_step_seconds': [audit * .5] * 2 + [audit] + [audit * .5] * 3,
        'checkpoint_seconds': [.5, 1.] if measured_aux else [0., 0.],
    }


class ProjectionTests(unittest.TestCase):
    def test_fixed_full_step_and_tail_costs_exact(self):
        records = [_record(arm) for arm in ARMS]
        result = timing.estimate_budget(records, pilot_rows=513, valid_rows=65, formal_rows=2049,
                                        preparation_seconds=12., formal_vocab_scale=1.5)
        arm = result['arm_seconds']['signed-pow2_l1']
        self.assertEqual((result['pilot_cells'], result['formal_cells']), (54, 90))
        pilot, formal = arm['pilot'], arm['formal']
        self.assertEqual((pilot['train_steps'], formal['train_steps']), (36, 198))
        self.assertEqual((pilot['validation_batches'], formal['validation_batches']), (8, 12))
        self.assertEqual((pilot['audit_batches'], formal['audit_batches']), (2, 2))
        self.assertEqual((pilot['checkpoint_writes'], formal['checkpoint_writes']), (6, 13))
        self.assertAlmostEqual(pilot['train_seconds'], (36 * 2. + 2.) * 1.25)
        self.assertAlmostEqual(formal['train_seconds'], (198 * 2. + 2.) * 1.5 * 1.25)
        self.assertAlmostEqual(pilot['validation_seconds'], 8 * 3. * 1.25)
        self.assertAlmostEqual(arm['audit_seconds'], (2. + 2 * 4. + 1. + 1.) * 1.25)
        self.assertAlmostEqual(pilot['setup_and_calibration_seconds'], (10. + .5) * 1.25)
        self.assertAlmostEqual(pilot['checkpoint_seconds'], (6 * 1. + 4 * .4) * 1.25)
        self.assertAlmostEqual(result['pilot_estimated_seconds'], 12. * 1.25 + 54 * pilot['total_seconds'])
        self.assertAlmostEqual(result['formal_estimated_seconds'], 12. * 1.25 + 90 * formal['total_seconds'])
        self.assertEqual(result, timing.estimate_budget(reversed(records), pilot_rows=513, valid_rows=65,
                                                        formal_rows=2049, preparation_seconds=12., formal_vocab_scale=1.5))

    def test_pilot_and_formal_caps_are_independent(self):
        records = [_record(arm, train=25., val=1., audit=1., measured_aux=False) for arm in ARMS]
        pilot_blocked = timing.estimate_budget(records, pilot_rows=513, valid_rows=65, formal_rows=513)
        self.assertFalse(pilot_blocked['pilot_within_budget'])
        self.assertTrue(pilot_blocked['formal_within_budget'])
        records = [_record(arm, train=2., val=1., audit=1., measured_aux=False) for arm in ARMS]
        formal_blocked = timing.estimate_budget(records, pilot_rows=513, valid_rows=65, formal_rows=40_000)
        self.assertTrue(formal_blocked['pilot_within_budget'])
        self.assertFalse(formal_blocked['formal_within_budget'])
        zeros = [_record(arm, train=0., val=0., audit=0., measured_aux=False) for arm in ARMS]
        cap = timing.estimate_budget(zeros, pilot_rows=1, valid_rows=1, formal_rows=1, preparation_seconds=46_080.)
        self.assertEqual(cap['pilot_estimated_seconds'], 57_600.)
        self.assertTrue(cap['pilot_within_budget'])

    def test_projection_rejects_incomplete_duplicate_and_nonfinite_profiles(self):
        records = [_record(arm) for arm in ARMS]
        kwargs = dict(pilot_rows=512, valid_rows=512, formal_rows=1000)
        with self.assertRaisesRegex(ValueError, 'all nine'):
            timing.estimate_budget(records[:-1], **kwargs)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            timing.estimate_budget(records[:-1] + [records[0]], **kwargs)
        records[0]['train_step_seconds'][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite'):
            timing.estimate_budget(records, **kwargs)


class ProbeTests(unittest.TestCase):
    def test_stop_and_both_timing_caps_block_before_cuda_or_scratch(self):
        with TemporaryDirectory() as directory:
            scratch = Path(directory) / 'not-created'
            with patch.object(timing, '_require_cuda_fp32') as check_cuda:
                cases = [({'stop': SimpleNamespace(requested=True)}, 'stop_requested'),
                         ({'deadline': 99.}, 'timing_cap'),
                         ({'preparation_seconds': 1800., 'deadline': 100_000.}, 'timing_cap')]
                for kwargs, reason in cases:
                    with self.subTest(**kwargs), patch.object(timing.time, 'monotonic', return_value=100.):
                        result = timing.profile(None, 'cuda:0', scratch=scratch, **kwargs)
                        self.assertEqual((result['status'], result['blocked_reason']), ('blocked', reason))
                        self.assertIsNone(result['estimate'])
                        self.assertEqual(result['records'], [])
                        self.assertFalse(scratch.exists())
                check_cuda.assert_not_called()

    def test_timer_syncs_and_reserves_before_each_repeat(self):
        timer = timing._Timer(torch.device('cuda:0'), None, deadline=10.)
        clock = [0.]

        def work():
            self.assertEqual(clock[0], 0.)
            clock[0] += 5.
            return 'done'

        def sync(device):
            self.assertEqual(str(device), 'cuda:0')
            self.assertEqual(clock[0], 5.)
            clock[0] += 1.

        with patch.object(timing.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(torch.cuda, 'synchronize', side_effect=sync) as mocked_sync:
            self.assertEqual(timer.measure('cold_calibration', work), (6., 'done'))
            with self.assertRaisesRegex(timing._Blocked, 'timing_reservation'):
                timer.measure('cold_calibration', work)
            mocked_sync.assert_called_once()
            # A first expensive call still has unknown duration; do not admit it if it overran.
            clock[0] = 0.
            with self.assertRaisesRegex(timing._Blocked, 'timing_cap'):
                timing._Timer(torch.device('cuda:0'), None, deadline=5.).measure('first_call', work)

    def test_arm_samples_distinct_phases_and_commits_real_atomic_probe_bytes(self):
        job = timing.PilotJob(100, *ARMS[0], .05)
        data = SimpleNamespace(train=object(), valid=object(), calibration=SimpleNamespace(tokens=[1], mask=[1]))
        model = torch.nn.Linear(2, 2)
        model.calibrate = lambda tokens, mask, batch: {'samples': len(tokens), 'batch': batch}
        model.optimizer_groups = lambda: [{'params': list(model.parameters())}]
        train = [torch.arange(i, i + 64) for i in range(0, 512, 64)]
        valid = [slice(i, i + 64) for i in range(0, 512, 64)]
        phases = []

        def measure(phase, work):
            phases.append(phase)
            return len(phases) / 10., work()

        with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]), \
                patch.object(torch.cuda, 'manual_seed'), \
                patch.object(timing, '_make_model', return_value=model), patch.object(timing, '_step') as step, \
                patch.object(timing.runner, '_rng', return_value={}), \
                patch.object(timing, '_validation_batch', return_value=(10, 1.)) as validation, \
                patch.object(timing, '_finish_audit', return_value={'calculated': True}):
            path = Path(directory) / 'resume.pt'
            record = timing._arm_probe(job, data, torch.device('cpu'), path, SimpleNamespace(measure=measure), train, valid)
            self.assertEqual(phases.count('train_step'), 8)
            self.assertEqual(phases.count('validation_batch'), 8)
            self.assertEqual(phases.count('audit_batch'), 8)
            self.assertEqual(phases.count('checkpoint_write'), 2)
            self.assertEqual(record['train_warmup_seconds'], [.3, .4])
            self.assertEqual(record['train_step_seconds'], [.5, .6, .7, .8, .9, 1.])
            self.assertEqual(step.call_count, 8)
            self.assertTrue(all('counters' not in call.kwargs for call in validation.call_args_list[:8]))
            self.assertTrue(all('counters' in call.kwargs for call in validation.call_args_list[8:]))
            self.assertEqual(record['checkpoint_bytes'], path.stat().st_size)
            self.assertGreater(record['checkpoint_bytes'], 0)
            self.assertTrue(path.with_name('budget.json').exists())
            audit = timing.runner.read_json(path.with_name('audit.json'))
            self.assertEqual(audit, {'checkpoint_sha256': timing.file_sha256(path), 'audit': {'calculated': True}})

    def test_profile_uses_all_arms_identical_order_and_temporary_scratch(self):
        n = 543
        data = SimpleNamespace(train=SimpleNamespace(labels=range(n)), valid=SimpleNamespace(labels=range(n)),
                               calibration=SimpleNamespace(tokens=[1]), vocab_size=16_384,
                               metadata={'internal_train': {'rows': 800}})
        perm = torch.arange(n - 1, -1, -1)
        seen = []

        def fake_arm(job, _data, device, path, timer, train_batches, validation_batches):
            self.assertIs(_data, data)
            self.assertEqual((job.seed, job.epochs, job.regularizer, str(device)), (100, 4, .05, 'cuda:0'))
            self.assertEqual((job.batch_size, job.width, job.steps, job.max_len, job.heads, job.ff_width),
                             (64, 128, 4, 64, 4, 256))
            self.assertTrue(path.parent.is_dir())
            self.assertTrue(torch.equal(torch.cat(train_batches), perm[:512]))
            self.assertEqual(validation_batches, [slice(i, i + 64) for i in range(0, 512, 64)])
            arm = job.qk_mode, job.mapping
            seen.append(arm)
            return _record(arm)

        with TemporaryDirectory() as directory, patch.object(timing, '_require_cuda_fp32'), \
                patch.object(torch.cuda, 'device', return_value=nullcontext()), \
                patch.object(torch.cuda, 'synchronize'), patch.object(torch.random, 'fork_rng', return_value=nullcontext()), \
                patch.object(timing.runner, 'order_for_epoch', return_value=perm) as order, \
                patch.object(timing, '_arm_probe', side_effect=fake_arm):
            scratch = Path(directory) / 'scratch'
            result = timing.profile(data, 'cuda:0', scratch=scratch, preparation_seconds=1.)
            order.assert_called_once_with(n, 100, 0)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(seen, list(ARMS))
            self.assertEqual(result['timing_total_seconds'], 1. + result['elapsed_seconds'])
            self.assertEqual(list(scratch.iterdir()), [])
            json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
