"""CPU-only synthetic trajectories, aggregation and transactional B3-R checks."""

from copy import deepcopy
from dataclasses import asdict
import io
import math
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from ptc_lif.neuron import PTCLIF
from ptc_lif.replay import replay_one_step as b2_one_step
from ptc_lif.shd import _read_json, _write_json
from ptc_lif import shd_b3_replay as b3
from ptc_lif.shd_train import RunConfig, _Classifier


def _set_rates(neuron):
    with torch.no_grad():
        neuron.a.zero_()
        neuron.f.fill_(math.log(4))
        neuron.d.fill_(math.log(2))


class ReplayTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.neuron = PTCLIF(1, 'polarity').double()
        _set_rates(self.neuron)

    def test_mean_in_rate_space_and_fp64_decomposition(self):
        currents = torch.tensor([[1.5, -1.5, .5, 1, -1], [.56, -.62, .8, 1, -1]],
                                dtype=torch.float64).unsqueeze(-1)
        factual = self.neuron(currents)
        fixed = b3.replay_one_step(self.neuron, currents, factual)
        self.assertTrue(torch.equal(fixed.prev_voltage[1, :, 0], currents.new_tensor([.5, -.5, .5, 0, 0])))
        self.assertEqual(fixed.prev_spike[1, :, 0].tolist(), [1, -1, 0, 1, -1])
        self.assertEqual(factual.spikes[1, :, 0].tolist(), [1, 0, 1, 1, -1])
        self.assertEqual(fixed.mid.spikes[1, :, 0].tolist(), [0, -1, 1, 1, -1])
        self.assertTrue(torch.equal(fixed.mid.pre_reset[:, 2:], factual.pre_reset[:, 2:]))
        self.assertTrue(torch.equal(fixed.d0.pre_reset[:, 2:], factual.pre_reset[:, 2:]))
        fired = fixed.prev_spike != 0
        v = fixed.prev_voltage[fired]
        torch.testing.assert_close((factual.pre_reset - fixed.mid.pre_reset)[fired], v.abs() / 9,
                                   atol=1e-15, rtol=0)
        torch.testing.assert_close((fixed.mid.pre_reset - fixed.d0.pre_reset)[fired], -v / 45,
                                   atol=1e-15, rtol=0)
        old = b2_one_step(self.neuron, currents, factual)
        self.assertTrue(torch.equal(fixed.d0.pre_reset, old.pre_reset_off))
        self.assertTrue(torch.equal(fixed.d0.spikes, old.spikes_off))
        self.assertTrue(torch.equal(fixed.retained_delta_d0, old.delta_u))
        self.assertFalse(fixed.mid.pre_reset.requires_grad)

    def test_original_must_reconstruct_every_field(self):
        current = torch.tensor([[1.5], [0.1]], dtype=torch.float64)
        factual = self.neuron(current)
        bad = factual.post_reset.detach().clone()
        bad[-1] += 1e-8
        with self.assertRaisesRegex(ValueError, 'exactly reconstruct'):
            b3.replay_one_step(self.neuron, current, factual._replace(post_reset=bad))

    def test_zero_gate_degeneracy_fixed_and_closed(self):
        g = torch.Generator().manual_seed(102)
        currents = torch.randn(11, 3, 2, generator=g)
        neuron = PTCLIF(2, 'polarity').float()
        with torch.no_grad():
            neuron.a.copy_(torch.tensor([-.123, .437]))
            neuron.f.copy_(torch.tensor([.356, -.129]))
        on = neuron(currents)
        fixed = b3.replay_one_step(neuron, currents, on)
        for alt in (fixed.mid, fixed.d0, b3.replay_window(neuron, currents, (0, 11)),
                    b3.replay_window(neuron, currents, (3, 7), factual=on)):
            self.assertTrue(b3._same(alt, on))

    def test_window_prefix_first_step_restore_and_splice_readout(self):
        current = torch.tensor([1.5, .56, .6, 0, 0], dtype=torch.float64).reshape(-1, 1, 1)
        factual = self.neuron(current)
        fixed = b3.replay_one_step(self.neuron, current, factual)
        self.assertTrue(b3._same(b3.replay_window(self.neuron, current, (2, 2)), factual))
        full = b3.replay_window(self.neuron, current, (0, 5))
        self.assertTrue(b3._same(b3.replay_window(self.neuron, current, (0, 5), factual=factual), full))
        self.assertTrue(b3._same(b3.replay_window(self.neuron, current, (0, 5),
                                                factual=factual),
                                 b3.replay_window(self.neuron, current, (0, len(current)))))
        closed = b3.replay_window(self.neuron, current, (1, 2), factual=factual)
        self.assertTrue(b3._same(closed, b3.replay_window(self.neuron, current, (1, 2))))
        for a, b, c in zip(closed, factual, fixed.mid, strict=True):
            self.assertTrue(torch.equal(a[:1], b[:1]))
            self.assertTrue(torch.equal(a[1], c[1]))
        self.assertEqual(factual.spikes.flatten().tolist(), [1, 1, 0, 0, 0])
        self.assertEqual(closed.spikes.flatten().tolist(), [1, 0, 1, 0, 0])
        self.assertAlmostEqual(closed.pre_reset[2].item(), .5 * closed.post_reset[1].item() + .6)
        self.assertNotEqual(closed.pre_reset[2].item(), factual.pre_reset[2].item())
        with self.assertRaisesRegex(ValueError, 'half-open'):
            b3.replay_window(self.neuron, current, (3, 6))

        model = SimpleNamespace(neuron=self.neuron, head=torch.nn.Linear(1, 3).double())
        with torch.no_grad():
            model.head.weight.copy_(current.new_tensor([[2], [-1], [.5]]))
            model.head.bias.copy_(current.new_tensor([.125, .25, -.5]))
        labels = torch.tensor([0])
        on = model.head(factual.spikes.mean(0))
        row = b3._window_stats(model, current, labels, factual, fixed, on, b3._head_stats(on, labels), (1, 2))
        self.assertEqual([part['spike_changes'] for part in row['after_by_step']], [1, 0, 0])
        self.assertEqual(row['closed_inside']['spike_changes'], 1)
        self.assertEqual(row['fixed_inside']['spike_changes'], 1)
        self.assertEqual(row['closed_after']['spike_changes'], 1)
        self.assertEqual(row['closed_exposure_inside']['positive'], {'fired': 1, 'nonzero_residual': 1})
        self.assertAlmostEqual(row['closed_readout']['margin_sum'], 1.075)
        self.assertAlmostEqual(row['fixed_readout']['margin_sum'], .475)
        decomp = row['logit_decomposition']
        self.assertAlmostEqual(decomp['inside']['sum'], -.3)
        self.assertAlmostEqual(decomp['after']['sum'], .3)
        self.assertEqual(decomp['actual']['sum'], 0)
        self.assertLessEqual(decomp['max_abs_reconstruction_error'], 1e-15)

    def test_threshold_bin_boundaries_and_factual_branch_transition(self):
        u = torch.tensor([-2.0, -1.5, -1.125, -1, -.875, -.5, 0, .5, .875, 1.125, 1.5, 2])
        self.assertEqual(b3._edge_bins(u).tolist(), [3, 2, 1, 0, 1, 2, 3, 2, 1, 1, 2, 3])
        currents = torch.tensor([[1.5, -1.5, .5], [.56, -.62, .8]], dtype=torch.float64).unsqueeze(-1)
        on = self.neuron(currents)
        fixed = b3.replay_one_step(self.neuron, currents, on)
        raw = b3._fixed_stats(on, fixed, b3._edge_bins(on.pre_reset))
        self.assertEqual(raw['mid'][0][0]['transition'][1], [1, 0, 0])  # silence → negative
        self.assertEqual(raw['mid'][2][0]['transition'][2], [0, 1, 0])  # positive → silence
        self.assertEqual(sum(x['positions'] for b in raw['mid'] for x in b), 6)
        self.assertEqual(sum(x['abs_realized_delta_sum'] for x in raw['mid'][1]), 0)


class ReplayPipelineTests(unittest.TestCase):
    WINDOWS = ((1, 2), (3, 4))

    def setUp(self):
        self.config = RunConfig('polarity', 0, 4, epochs=1, batch_size=2, channels=1, hidden=1, classes=2)
        self.model = _Classifier(self.config)
        _set_rates(self.model.neuron)
        with torch.no_grad():
            self.model.input.weight.fill_(1)
            self.model.head.weight.copy_(torch.tensor([[2], [-1.0]]))
            self.model.head.bias.copy_(torch.tensor([.125, .25]))
        self.val_ids = [4, 6, 7]
        inputs = torch.tensor([[1.5, -1.5, .5], [.56, -.62, .8], [.6, -.6, 0],
                               [0, 0, 1], [0, 0, 0]]).unsqueeze(-1)
        labels = torch.tensor([0, 1, 1])
        self.calls = []

        def batch(ids, device):
            self.calls.append(list(ids))
            self.assertEqual(str(device), 'cpu')
            indices = [self.val_ids.index(i) for i in ids]
            return inputs[:, indices], labels[indices]

        self.cache = SimpleNamespace(val_ids=self.val_ids, steps=5, batch=batch)
        with torch.no_grad():
            accuracy = (self.model(inputs).argmax(1) == labels).float().sum().item() / len(labels)
        self.state = {'config': asdict(self.config), 'best_model': deepcopy(self.model.state_dict()),
                      'best_val_accuracy': accuracy, 'status': 'complete', 'best_epoch': 1}

    def _evaluate(self, stop=lambda: None):
        return b3._evaluate(self.state, self.config, self.cache, torch.device('cpu'), stop, windows=self.WINDOWS)

    def _plan(self, raw, path):
        checkpoints, old_rows = {}, {}
        for seed in range(10):
            s = str(seed)
            checkpoints[s] = path / f'b1_{seed}.pt'
            checkpoints[s].write_text(f'synthetic checkpoint {seed}', encoding='utf-8')
            old_rows[s] = path / f'b2_{seed}.json'
            old_rows[s].write_text(f'synthetic B2 reference {seed}', encoding='utf-8')
        b2 = {'best_epoch': 1, 'samples': 3, 'on_correct': raw['closed']['on']['correct'],
              'd0_correct': raw['closed']['d0']['readout']['correct'],
              'd0_fixed_transition': [b3._pool(x)['transition'] for x in raw['fixed']['d0']]}
        return {'schema': b3.SCHEMA, 'seeds': list(range(10)), 'windows': [list(x) for x in self.WINDOWS],
                'sign_order': list(b3.SIGN_ORDER), 'threshold_distance_edges': list(b3.THRESHOLD_EDGES),
                'post_steps': 20, 'steps': 5, 'hidden': 1, 'classes': 2, 'validation_samples': 3,
                'freeze_sha256': 'synthetic-freeze', 'b2_reference_by_seed': {str(s): b2 for s in range(10)},
                'checkpoint_sha256_by_seed': {k: b3._sha256(p) for k, p in checkpoints.items()},
                'b2_seed_sha256_by_seed': {k: b3._sha256(p) for k, p in old_rows.items()}}, checkpoints, old_rows

    def test_validation_isolation_b2_equivalence_and_pause(self):
        raw = self._evaluate()
        self.assertEqual(self.calls, [[4, 6], [7]])
        self.assertTrue(all(torch.equal(self.state['best_model'][k], v) for k, v in self.model.state_dict().items()))
        self.assertEqual(raw['closed']['on']['samples'], 3)
        self.assertEqual(raw['windows'][0]['closed_after']['positions'], 9)
        data, labels = self.cache.batch(self.val_ids, torch.device('cpu'))
        with torch.no_grad():
            cur = self.model.input(data)
            factual = self.model.neuron(cur)
            fixed = b2_one_step(self.model.neuron, cur, factual)
            for branch, sign in enumerate(b3.SIGN_ORDER):
                mask = fixed.prev_spike == sign
                off = fixed.spikes_off[mask].long() + 1
                on = factual.spikes[mask].long() + 1
                expected = torch.bincount(on * 3 + off, minlength=9).reshape(3, 3).tolist()
                self.assertEqual(expected, b3._pool(raw['fixed']['d0'][branch])['transition'])
            ablated = deepcopy(self.model.neuron)
            ablated.d.zero_()
            old_correct = (self.model.head(ablated(cur).spikes.mean(0)).argmax(1) == labels).sum().item()
            self.assertEqual(raw['closed']['d0']['readout']['correct'], old_correct)
        calls_before = len(self.calls)
        self.assertIsNone(self._evaluate(stop=iter([None, 'stop']).__next__))
        self.assertEqual(self.calls[calls_before:], [[4, 6]])
        self.state['best_val_accuracy'] = -1
        with self.assertRaisesRegex(ValueError, 'saved best validation correct count'):
            self._evaluate()

    def test_atomic_resume_and_independent_recomputation_from_json(self):
        raw = self._evaluate()
        configs = [SimpleNamespace(seed=s) for s in range(10)]
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            out = root / 'out'
            plan, checkpoints, old = self._plan(raw, root)
            calls = []

            def evaluate(cfg):
                calls.append(cfg.seed)
                result = deepcopy(raw)
                on = result['closed']['on']['correct']
                result['closed']['mid']['readout']['correct'] = on - (cfg.seed >= 5)
                result['closed']['mid_to_d0']['readout']['correct'] = result['closed']['d0']['readout']['correct']
                return 1, result

            def run(fn=evaluate, *, plan=plan, selected=None):
                return b3._run_seeds(out, plan, configs, checkpoints, old, fn, lambda: None, selected=selected)

            self.assertTrue(run(selected=0))
            init_seed_bytes = (out / 'seed0.json').read_bytes()
            self.assertFalse((out / 'seed1.json').exists())
            self.assertFalse(run(lambda cfg: (1, None)))
            self.assertFalse((out / 'seed1.json').exists())
            self.assertFalse(list(out.glob('*.tmp')))
            with self.assertRaisesRegex(ValueError, 'missing replay result'):
                b3.summarize_replay(out)
            with self.assertRaisesRegex(ValueError, 'Incompatible settings'):
                run(plan=dict(plan, freeze_sha256='modified'), selected=0)
            self.assertTrue(run())
            self.assertEqual(calls, list(range(10)))
            self.assertEqual((out / 'seed0.json').read_bytes(), init_seed_bytes)
            summary = b3.summarize_replay(out)
            self.assertEqual(summary['metrics']['closed']['on']['samples'], 30)
            self.assertEqual(summary['metrics']['fixed']['d0']['total']['positions'], 150)
            paired = summary['delta_split_pp']
            self.assertEqual(paired['by_seed']['2'], 0)
            self.assertAlmostEqual(paired['by_seed']['7'], 100 / 3)
            self.assertAlmostEqual(paired['mean'], 100 / 6)
            half = 2.2621571628540993 * (100 / 6) / 3
            self.assertAlmostEqual(paired['ci95'][0], 100 / 6 - half)
            self.assertAlmostEqual(paired['ci95'][1], 100 / 6 + half)
            self.assertEqual(summary['seed_sha256']['0'], b3._sha256(out / 'seed0.json'))
            self.assertEqual(b3.main(['--summarize', '--out', str(out)]), 0)
            self.assertEqual(_read_json(out / 'replay-summary.json'), summary)
            row = _read_json(out / 'seed0.json')
            row['raw']['closed']['d0']['readout']['correct'] = (row['raw']['closed']['d0']['readout']['correct'] + 1) % 4
            _write_json(out / 'seed0.json', row)
            with self.assertRaisesRegex(ValueError, 'disagree with B2'):
                b3.summarize_replay(out)

    def test_changed_input_refuses_seed_commit(self):
        raw = self._evaluate()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / 'out'
            plan, checkpoints, old = self._plan(raw, root)

            def evaluate(cfg):
                old[str(cfg.seed)].write_text('changed while evaluating', encoding='utf-8')
                return 1, raw

            with self.assertRaisesRegex(ValueError, 'changed during replay'):
                b3._run_seeds(out, plan, [self.config], checkpoints, old, evaluate, lambda: None)
            self.assertFalse((out / 'seed0.json').exists())
            self.assertFalse(list(out.glob('*.tmp')))

    def test_output_cannot_overlap_read_only_inputs(self):
        root = Path.cwd()
        for out, source in ((root / 'results', root / 'results' / 'shd'),
                            (root / 'results' / 'shd' / 'replay', root / 'results' / 'shd'),
                            (root / 'results' / 'shd', root / 'results' / 'shd')):
            with self.assertRaisesRegex(ValueError, 'nonoverlapping'):
                b3._nonoverlap(out, source)

    def test_run_verifies_freeze_at_both_boundaries_even_when_paused(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            args = SimpleNamespace(out=root / 'new', b1=root / 'b1', b2_replay=root / 'b2',
                                   cache=root / 'cache.npz', freeze=root / 'freeze.json')
            args.freeze.write_text('frozen', encoding='utf-8')
            fake_freeze = SimpleNamespace(verify_freeze=lambda *a, **kw: calls.append((a, kw)))
            calls = []
            with patch.dict('sys.modules', {'ptc_lif.shd_b3_freeze': fake_freeze}), \
                    patch.object(b3, '_verified_run', return_value=False):
                self.assertFalse(b3._run(args, lambda: None))
            self.assertEqual(calls, [((args.freeze.resolve(),), {'stage': 'replay', 'cache': args.cache.resolve(),
                                                                'b1': args.b1.resolve(), 'b2_replay': args.b2_replay.resolve()})] * 2)


if __name__ == '__main__':
    unittest.main()
