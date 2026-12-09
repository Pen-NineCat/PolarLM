from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch

from polarenc.frozen_probe_model import FrozenProbeClassifier, ProbeJob
from polarenc.runner import Job, best_model
from polarenc.sign_dose_model import DoseJob


PREFIXES = ('token_embedding.', 'position_embedding.', 'embed.')
VOCAB_SIZE = 13
SEED = 42


class SignDoseTest(unittest.TestCase):
    def setUp(self):
        source_job = Job(seed=1, regularizer=.1, embed='signed', deep='binary',
                         steps=4, width=8, max_len=5, heads=2, ff_width=12)
        with torch.random.fork_rng(devices=[]), torch.device('cpu'), torch.no_grad():
            torch.random.default_generator.manual_seed(source_job.seed)
            self.source = source_job.model(VOCAB_SIZE)
            # Guarantee negative, zero and positive codes in every slot, even
            # though the other channels still depend on the token and position.
            projection = self.source.embed.projection
            projection.weight.view(4, 8, 8)[:, :3].zero_()
            projection.bias.view(4, 8)[:, :3].copy_(torch.tensor([-.8, 0., .8]))
            self.source.embed.quantizer.set_calibration(torch.tensor([.35, .45, .55, .65]),
                                                        torch.tensor([.2, .3, .4, .5]))
        # Only the prefix should load; unrelated source suffix tensors are unusable.
        state = {key: value.clone() if key.startswith(PREFIXES) else torch.full_like(value, float('nan'))
                 for key, value in self.source.state_dict().items()}
        self.job = DoseJob(source_job=source_job, source_state=state, signed_slots=(0, 2), seed=SEED)
        self.ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 0, 0, 0]])
        self.valid = self.ids != 0

    def assert_tensor_dict_equal(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for name, tensor in left.items():
            self.assertTrue(torch.equal(tensor, right[name]), name)

    def test_exact_slot_mask_events_and_pad(self):
        model = self.job.model(VOCAB_SIZE)
        self.assertIsInstance(model, FrozenProbeClassifier)
        self.assertTrue(torch.equal(dict(model.named_buffers())['_signed_mask'],
                                    torch.tensor([True, False, True, False])))
        self.assertEqual(model._signed_mask.dtype, torch.bool)
        self.assertEqual(model._signed_mask.device, model.token_embedding.weight.device)
        raw, consumer = model.prefix_outputs(self.ids, self.valid)
        self.assertTrue(torch.equal(raw, self.source.embed_spikes(self.ids, self.valid)))
        self.assertTrue((raw < 0).flatten(1).any(dim=1).all())
        expected = torch.stack((raw[0], raw[1].abs(), raw[2], raw[3].abs()))
        self.assertTrue(torch.equal(consumer, expected))
        self.assertTrue(torch.equal(consumer != 0, raw != 0))
        self.assertFalse(consumer[:, ~self.valid].count_nonzero())
        self.assertFalse(raw.requires_grad)
        self.assertFalse(consumer.requires_grad)

    @torch.no_grad()
    def test_endpoints_match_probe_initialization_and_forward(self):
        rng_before = torch.get_rng_state()
        for slots, arm in (((), 'abs'), ((0, 1, 2, 3), 'signed')):
            with self.subTest(arm=arm):
                model = replace(self.job, signed_slots=slots).model(VOCAB_SIZE).eval()
                probe = ProbeJob(self.job.source_job, self.job.source_state, arm, SEED).model(VOCAB_SIZE).eval()
                self.assert_tensor_dict_equal(model.state_dict(), probe.state_dict())
                self.assert_tensor_dict_equal(dict(model.named_parameters()), dict(probe.named_parameters()))
                for a, b in zip(model.prefix_outputs(self.ids, self.valid), probe.prefix_outputs(self.ids, self.valid)):
                    self.assertTrue(torch.equal(a, b))
                logits, loss, stats = model(self.ids, self.valid, details=True)
                ref_logits, ref_loss, ref_stats = probe(self.ids, self.valid, details=True)
                self.assertTrue(torch.equal(logits, ref_logits))
                self.assertTrue(torch.equal(loss, ref_loss))
                for stage in stats:
                    self.assert_tensor_dict_equal(stats[stage], ref_stats[stage])
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))

    def test_actual_inputs_raw_diagnostics_and_frozen_prefix(self):
        model = self.job.model(VOCAB_SIZE).train()
        self.assertEqual((self.job.epochs, self.job.batch_size, self.job.regularizer), (6, 64, .20))
        self.assertEqual((model.embed.mode, model.deep.mode), ('signed', 'binary'))
        torch.testing.assert_close(model.deep.theta, torch.full((4,), .4))
        self.assertTrue(torch.equal(model.deep.window, torch.full((4,), .25)))
        raw, consumer = model.prefix_outputs(self.ids, self.valid)
        grad_modes, suffix_inputs = [], []
        with model.embed.quantizer.register_forward_pre_hook(lambda *_: grad_modes.append(torch.is_grad_enabled())), \
             model.block.register_forward_pre_hook(lambda _, args: suffix_inputs.append(args[0])):
            logits, loss, stats = model(self.ids, self.valid, details=True)
        self.assertEqual(grad_modes, [False])
        self.assertEqual(len(suffix_inputs), 1)
        self.assertFalse(suffix_inputs[0].requires_grad)
        self.assertTrue(torch.equal(suffix_inputs[0], consumer))
        self.assertTrue(torch.equal(model.embed_spikes(self.ids, self.valid), consumer))
        self.assertTrue(torch.equal(model.from_embed(consumer, self.valid), logits))
        self.assertTrue(torch.equal(stats['embed']['codes'], raw))
        self.assertTrue(torch.equal(stats['embed']['neg'], (raw < 0).sum(dim=(1, 2))))
        self.assertTrue(torch.equal(stats['embed']['event'], (raw != 0).sum(dim=(1, 2))))

        (logits.square().sum() + loss).backward()
        suffix_params = []
        for key, param in model.named_parameters():
            if key.startswith(PREFIXES):
                self.assertFalse(param.requires_grad, key)
                self.assertIsNone(param.grad, key)
            else:
                self.assertTrue(param.requires_grad, key)
                suffix_params.append(id(param))
        self.assertIsNotNone(model.deep.rho.grad)
        self.assertCountEqual(suffix_params, [id(p) for g in model.optimizer_groups() for p in g['params']])
        self.assert_tensor_dict_equal({k: v for k, v in model.state_dict().items() if k.startswith(PREFIXES)},
                                      {k: v for k, v in self.job.source_state.items() if k.startswith(PREFIXES)})

    def test_runner_checkpoint_load_uses_job_mask_not_saved_state(self):
        saved = self.job.model(VOCAB_SIZE).state_dict()
        self.assertNotIn('_signed_mask', saved)
        # Deliberately use a different job mask to isolate which source supplies it.
        other = replace(self.job, signed_slots=(1, 3), seed=SEED + 1)
        loaded = best_model(other, SimpleNamespace(vocab_size=VOCAB_SIZE), {'best': {'model': saved}},
                            torch.device('cpu'))
        self.assertFalse(loaded.training)
        self.assert_tensor_dict_equal(loaded.state_dict(), saved)
        self.assertTrue(torch.equal(loaded._signed_mask, torch.tensor([False, True, False, True])))
        self.assertEqual(self.job.model(VOCAB_SIZE).to('meta')._signed_mask.device.type, 'meta')

    def test_rejects_invalid_slots_and_non_sb_sources(self):
        with self.assertRaises(TypeError):
            DoseJob(self.job.source_job, self.job.source_state, (), SEED)
        for slots in ((2, 1), (2, 2), (-1,), (4,), (0.5,), (True,), [0]):
            with self.subTest(slots=slots), self.assertRaisesRegex(ValueError, 'signed_slots'):
                replace(self.job, signed_slots=slots)
        for embed, deep in (('magnitude', 'binary'), ('binary', 'binary'), ('signed', 'signed')):
            with self.subTest(embed=embed, deep=deep), self.assertRaisesRegex(ValueError, 'SB'):
                replace(self.job, source_job=replace(self.job.source_job, embed=embed, deep=deep))


if __name__ == '__main__':
    unittest.main()
