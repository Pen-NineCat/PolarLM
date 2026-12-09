import json
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest

import torch

from polarenc.audit import audit_model, entropy, exposure_checks
from polarenc.runner import (Job, atomic_file, atomic_json, best_model, configure_device, order_for_epoch,
                             read_checkpoint, single_writer, stop_signals, train)


def tiny_bundle():
    gen = torch.Generator().manual_seed(594)

    def split(n):
        tokens = torch.randint(1, 23, (n, 8), generator=gen)
        lengths = torch.randint(1, 9, (n,), generator=gen)
        mask = torch.arange(8)[None, :] < lengths[:, None]
        return SimpleNamespace(tokens=tokens.masked_fill(~mask, 0), mask=mask,
                               labels=torch.arange(n) % 2, ids=torch.arange(n))
    return SimpleNamespace(vocab_size=23, train=split(11), valid=split(7), calibration=split(7))


class Resume(unittest.TestCase):
    def assert_tree(self, x, y):
        if isinstance(x, torch.Tensor):
            self.assertTrue(torch.equal(x, y))
        elif isinstance(x, dict):
            self.assertEqual(x.keys(), y.keys())
            for key in x:
                self.assert_tree(x[key], y[key])
        elif isinstance(x, (tuple, list)):
            self.assertEqual(len(x), len(y))
            for a, b in zip(x, y):
                self.assert_tree(a, b)
        else:
            self.assertEqual(x, y)

    def check_resume(self, request):
        device = configure_device(request)
        job = Job(100, .05, 'signed', epochs=3, batch_size=4, width=8, max_len=8, ff_width=16)
        data = tiny_bundle()
        quiet = lambda *a, **k: None
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            continuous, interrupted = directory/'continuous', directory/'interrupted'
            self.assertEqual(train(job, data, continuous, 'fixture', device, emit=quiet), 'complete')
            with stop_signals() as stop:
                def raise_after_second_step():
                    s = read_checkpoint(interrupted, 'fixture')
                    if s['completed_steps'] == 2 and not stop.requested:
                        signal.raise_signal(signal.SIGINT)
                self.assertEqual(train(job, data, interrupted, 'fixture', device, checkpoint_every=2,
                                       stop=stop, emit=quiet, on_checkpoint=raise_after_second_step), 'paused')
                self.assertTrue(stop.requested)
            a = read_checkpoint(interrupted, 'fixture')
            self.assertEqual((a['epoch'], a['next_batch'], a['completed_steps']), (0, 2, 2))
            with self.assertRaises(ValueError):
                read_checkpoint(interrupted, 'fixture', complete=True)
            with self.assertRaises(ValueError):
                train(job, data, interrupted, 'changed', device, emit=quiet)
            self.assertEqual(train(job, data, interrupted, 'fixture', device, emit=quiet), 'complete')
            a, b = (read_checkpoint(p, 'fixture', complete=True) for p in (interrupted, continuous))
            for k in ('model', 'optimizer', 'rng', 'best', 'completed_steps', 'calibration'):
                self.assert_tree(a[k], b[k])
            self.assertEqual(a['completed_steps'], 9)
            for x, y in zip(a['history'], b['history']):
                self.assert_tree({k: v for k, v in x.items() if k != 'elapsed_seconds'},
                                 {k: v for k, v in y.items() if k != 'elapsed_seconds'})
            audited = audit_model(best_model(job, data, a, device), data.valid, 4, device)
            self.assertEqual(audited['correct'], a['best']['correct'])
            for site in ('embed', 'deep'):
                for stats in audited['sites'][site]['steps']:
                    self.assertEqual(stats['denominator'], 8 * int(data.valid.mask.sum()))

    def test_sigint_resume_cpu_is_bitwise_equal(self):
        self.check_resume('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_sigint_resume_cuda_is_bitwise_equal(self):
        self.check_resume('cuda')

    def test_epoch_order_explicit_pairing(self):
        self.assertTrue(torch.equal(order_for_epoch(128, 5, 1), order_for_epoch(128, 5, 1)))
        self.assertFalse(torch.equal(order_for_epoch(128, 5, 1), order_for_epoch(128, 5, 2)))

    def test_atomic_write_leaves_previous_commit_and_writer_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            atomic_json(p/'state.json', {'epoch': 1})
            def fail(handle):
                handle.write(b'incomplete')
                raise RuntimeError('simulated interruption')
            with self.assertRaisesRegex(RuntimeError, 'simulated'):
                atomic_file(p/'state.json', fail)
            self.assertEqual(json.loads((p/'state.json').read_text()), {'epoch': 1})
            self.assertEqual(list(p.iterdir()), [p/'state.json'])
            with single_writer(p):
                with self.assertRaisesRegex(RuntimeError, 'already holds'):
                    with single_writer(p):
                        self.fail('Unexpected double acquisition')
            with single_writer(p):
                pass


class Exposure(unittest.TestCase):
    def test_gate_exact_boundaries(self):
        def record(mode, *, pos, neg):
            site = {'mode': mode, 'steps': [dict(denominator=20_000, event=pos+neg, pos=pos, neg=neg)]}
            return dict(correct=55, n=100, params=1000, sites={'embed': site, 'deep': site})
        audits = {'binary': record('binary', pos=3400, neg=0), 'signed': record('signed', pos=3600, neg=400)}
        self.assertEqual(exposure_checks(audits, baseline='binary', majority_correct=50), [])
        audits['signed'] = record('signed', pos=3601, neg=399)
        self.assertIn('dual-tail exposure insufficient', '\n'.join(exposure_checks(audits, baseline='binary', majority_correct=50)))
        audits['signed'] = record('signed', pos=3500, neg=900)
        self.assertIn('max activity gap', '\n'.join(exposure_checks(audits, baseline='binary', majority_correct=50)))

    def test_entropy_plugin_bounds(self):
        self.assertEqual(entropy([0, 40]), 0.)
        self.assertEqual(entropy([50, 50]), 1.)
        self.assertEqual(entropy([25, 25, 50]), 1.5)


if __name__ == '__main__':
    unittest.main()
