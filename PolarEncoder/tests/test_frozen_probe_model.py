from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from polarenc.frozen_probe_model import ProbeJob
from polarenc.model import RATE_TARGET
from polarenc.runner import Job, configure_device, read_checkpoint, train


PREFIXES = ('token_embedding.', 'position_embedding.', 'embed.')
VOCAB_SIZE = 17
PROBE_SEED = 72


def source_job(mode):
    return Job(seed=11 if mode == 'signed' else 22, regularizer=.1, embed=mode, epochs=1,
               batch_size=4, steps=2, width=8, max_len=6, heads=2, ff_width=12)


def source_fixture(mode):
    job = source_job(mode)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(job.seed)
        model = job.model(VOCAB_SIZE)
    model.embed.quantizer.set_calibration(torch.tensor([.35, .55]), torch.tensor([.2, .3]))
    # The prefix must load, but even unusable suffix tensors must be ignored.
    checkpoint = {name: value.clone() if name.startswith(PREFIXES) else torch.full_like(value, float('nan'))
                  for name, value in model.state_dict().items()}
    return job, model, checkpoint


def fake_data():
    rng = torch.Generator().manual_seed(314)

    def split(n):
        tokens = torch.randint(1, VOCAB_SIZE, (n, 6), generator=rng)
        lengths = torch.randint(1, 7, (n,), generator=rng)
        mask = torch.arange(6) < lengths[:, None]
        return SimpleNamespace(tokens=tokens.masked_fill(~mask, 0), mask=mask, labels=torch.arange(n) % 2)

    return SimpleNamespace(vocab_size=VOCAB_SIZE, train=split(11), valid=split(7), calibration=split(5))


class FrozenProbeTest(unittest.TestCase):
    def setUp(self):
        self.signed_job, self.signed_source, self.signed_state = source_fixture('signed')
        self.mb_job, self.mb_source, self.mb_state = source_fixture('magnitude')
        self.batch = fake_data().train

    def probe(self, arm):
        if arm == 'mb':
            return ProbeJob(self.mb_job, self.mb_state, arm, PROBE_SEED)
        return ProbeJob(self.signed_job, self.signed_state, arm, PROBE_SEED)

    def test_loads_only_required_prefix_and_matches_fresh_suffix_across_arms(self):
        signed_job = self.probe('signed')
        self.assertEqual((signed_job.epochs, signed_job.batch_size, signed_job.regularizer), (6, 64, .20))
        rng_before = torch.get_rng_state()
        models = {arm: self.probe(arm).model(VOCAB_SIZE) for arm in ('signed', 'abs', 'mb')}
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        different_seed = replace(signed_job, seed=PROBE_SEED + 1).model(VOCAB_SIZE)
        for arm, model in models.items():
            with self.subTest(arm=arm):
                self.assertEqual(model.embed.mode, 'magnitude' if arm == 'mb' else 'signed')
                self.assertEqual(model.deep.mode, 'binary')
                for name, state in model.state_dict().items():
                    if name.startswith(PREFIXES):
                        self.assertTrue(torch.equal(state, self.probe(arm).source_state[name]), name)
                        self.assertNotEqual(state.data_ptr(), self.probe(arm).source_state[name].data_ptr(), name)
                    else:
                        self.assertTrue(torch.isfinite(state).all(), name)
                        self.assertTrue(torch.equal(state, models['signed'].state_dict()[name]), name)
                for name, param in model.named_parameters():
                    self.assertEqual(param.requires_grad, not name.startswith(PREFIXES), name)
                torch.testing.assert_close(model.deep.theta, torch.full((model.steps,), .4))
                self.assertTrue(torch.equal(model.deep.window, torch.full((model.steps,), .25)))
                self.assertFalse(torch.equal(model.block.qkv.weight, different_seed.block.qkv.weight))

    def test_rejects_incompatible_or_incomplete_source_prefix(self):
        with self.assertRaisesRegex(ValueError, 'requires a magnitude'):
            ProbeJob(self.signed_job, self.signed_state, 'mb', PROBE_SEED)
        with self.assertRaisesRegex(ValueError, 'requires a signed'):
            ProbeJob(self.mb_job, self.mb_state, 'abs', PROBE_SEED)
        with self.assertRaisesRegex(ValueError, 'Unknown frozen probe arm'):
            ProbeJob(self.signed_job, self.signed_state, 'other', PROBE_SEED)
        state = {name: value for name, value in self.signed_state.items() if name.startswith(PREFIXES)}
        job = replace(self.probe('signed'), source_state=state)
        job.model(VOCAB_SIZE)  # No suffix keys required.
        del state['embed.quantizer.window']
        with self.assertRaisesRegex(RuntimeError, 'quantizer.window'):
            job.model(VOCAB_SIZE)

    def test_raw_codes_consumer_codes_and_actual_suffix_input(self):
        ids, mask = self.batch.tokens, self.batch.mask
        expected_signed = self.signed_source.embed_spikes(ids, mask)
        expected_mb = self.mb_source.embed_spikes(ids, mask)
        self.assertTrue((expected_signed < 0).any())  # Non-vacuous abs comparison.
        self.assertFalse(torch.equal(expected_mb, expected_signed.abs()))
        for arm in ('signed', 'abs', 'mb'):
            with self.subTest(arm=arm):
                model = self.probe(arm).model(VOCAB_SIZE).train()
                raw, consumer = model.prefix_outputs(ids, mask)
                expected = expected_mb if arm == 'mb' else expected_signed
                self.assertTrue(torch.equal(raw, expected))
                self.assertTrue(torch.equal(consumer, expected.abs() if arm == 'abs' else expected))
                self.assertTrue(torch.equal(raw != 0, consumer != 0))
                self.assertFalse((consumer[:, ~mask] != 0).any())
                grad_modes, suffix_inputs = [], []
                with model.embed.quantizer.register_forward_pre_hook(lambda *_: grad_modes.append(torch.is_grad_enabled())), \
                     model.block.register_forward_pre_hook(lambda _, args: suffix_inputs.append(args[0])):
                    logits, _, details = model(ids, mask, details=True)
                self.assertEqual(grad_modes, [False])
                self.assertEqual(len(suffix_inputs), 1)
                self.assertTrue(torch.equal(suffix_inputs[0], consumer))
                self.assertTrue(torch.equal(details['embed']['codes'], raw))
                self.assertTrue(torch.equal(model.embed_spikes(ids, mask), consumer))
                self.assertTrue(torch.equal(model.from_embed(consumer, mask), logits))

    def test_calibration_is_report_only_and_optimizer_updates_only_suffix(self):
        model = self.probe('abs').model(VOCAB_SIZE)
        # Test the no-tuning contract even for a model whose threshold has moved.
        with torch.no_grad():
            model.deep.rho.add_(.1)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        report = model.calibrate(self.batch.tokens, self.batch.mask, 2)
        self.assertTrue(torch.equal(report['deep']['theta'], torch.full((model.steps,), .4)))
        self.assertTrue(torch.equal(report['deep']['window'], torch.full((model.steps,), .25)))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)

        groups = model.optimizer_groups()
        self.assertEqual(len(groups), 2)
        grouped = [id(param) for group in groups for param in group['params']]
        trainable = [id(param) for param in model.parameters() if param.requires_grad]
        self.assertCountEqual(grouped, trainable)
        self.assertIn(id(model.deep.rho), [id(param) for group in groups if group['weight_decay'] == 0.
                                          for param in group['params']])
        logits, loss, details = model(self.batch.tokens, self.batch.mask, details=True)
        events = details['deep']['event'].sum(dim=1)
        expected = (events / (self.batch.mask.sum() * model.width) - RATE_TARGET).abs().mean()
        torch.testing.assert_close(loss, expected, atol=0, rtol=0)
        optimizer = torch.optim.AdamW(groups, lr=3e-4)
        (torch.nn.functional.cross_entropy(logits, self.batch.labels) + .20 * loss).backward()
        self.assertIsNotNone(model.deep.rho.grad)
        self.assertTrue(torch.isfinite(model.deep.rho.grad).all())
        optimizer.step()
        self.assertFalse(torch.equal(model.deep.rho, before['deep.rho']))
        for name, value in model.state_dict().items():
            if name.startswith(PREFIXES):
                self.assertTrue(torch.equal(value, before[name]), name)
        for name, param in model.named_parameters():
            if name.startswith(PREFIXES):
                self.assertIsNone(param.grad, name)

    def assert_tree_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_tree_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            for a, b in zip(left, right, strict=True):
                self.assert_tree_equal(a, b)
        else:
            self.assertEqual(left, right)

    def test_cpu_resume_matches_uninterrupted_with_fake_data(self):
        data = fake_data()
        device = configure_device('cpu')
        quiet = lambda *args, **kwargs: None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_dir = root / 'source'
            self.assertEqual(train(self.signed_job, data, source_dir, 'source', device, emit=quiet), 'complete')
            source = read_checkpoint(source_dir, 'source', complete=True)['best']['model']
            job = ProbeJob(source_job=self.signed_job, source_state=source, arm='abs', seed=PROBE_SEED,
                           epochs=2, batch_size=4, regularizer=.20)
            full, paused = root / 'full', root / 'paused'
            self.assertEqual(train(job, data, full, 'probe', device, emit=quiet), 'complete')
            self.assertEqual(train(job, data, paused, 'probe', device, max_new_steps=2, emit=quiet), 'paused')
            partial = read_checkpoint(paused, 'probe')
            self.assertEqual((partial['epoch'], partial['next_batch'], partial['completed_steps']), (0, 2, 2))
            self.assertEqual(train(job, data, paused, 'probe', device, emit=quiet), 'complete')
            left, right = (read_checkpoint(path, 'probe', complete=True) for path in (full, paused))
            for key in ('model', 'optimizer', 'rng', 'best', 'completed_steps', 'calibration', 'params'):
                self.assert_tree_equal(left[key], right[key])
            self.assertEqual(right['completed_steps'], 6)
            for a, b in zip(left['history'], right['history'], strict=True):
                self.assert_tree_equal({k: v for k, v in a.items() if k != 'elapsed_seconds'},
                                       {k: v for k, v in b.items() if k != 'elapsed_seconds'})
            for name, value in source.items():
                if name.startswith(PREFIXES):
                    for snapshot in (partial['model'], right['model'], right['best']['model']):
                        self.assertTrue(torch.equal(snapshot[name], value), name)


if __name__ == '__main__':
    unittest.main()
