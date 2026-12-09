from dataclasses import replace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from polarenc.adaptive_probe_model import (
    ADAPTIVE_ARMS,
    PREFIX_PARAMETER_NAMES,
    PREFIX_STATE_NAMES,
    PREFIX_WINDOW_NAME,
    SUFFIX_STATE_NAMES,
    AdaptiveProbeJob,
)
from polarenc.frozen_probe_model import ProbeJob
from polarenc.model import RATE_TARGET, _rate_loss
from polarenc.runner import Job

VOCAB_SIZE = 15


class AdaptiveProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    def setUp(self):
        self.source_job = Job(seed=0, regularizer=.20, embed='signed', deep='binary', steps=4,
                              width=8, max_len=6, heads=2, ff_width=12)
        self.reader_seed = 4200 + self.source_job.seed
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.source_job.seed)
            self.source = self.source_job.model(VOCAB_SIZE)
        self.source.embed.quantizer.set_calibration(torch.tensor([.35, .48, .62, .75]),
                                                    torch.tensor([.19, .30, .28, .37]))
        # A poisoned old suffix makes accidental inheritance visible (including buffers).
        self.source_state = {name: value.clone() if name in PREFIX_STATE_NAMES else torch.full_like(value, float('nan'))
                             for name, value in self.source.state_dict().items()}
        self.ids = torch.tensor([[1, 3, 2, 5, 0, 0], [7, 4, 0, 0, 0, 0], [5, 6, 9, 1, 3, 2]])
        self.mask = self.ids != 0
        self.labels = torch.tensor([0, 1, 0])

    def job(self, arm):
        return AdaptiveProbeJob(source_job=self.source_job, source_state=self.source_state,
                                arm=arm, seed=self.reader_seed)

    def test_exact_prefix_and_whole_reset_suffix(self):
        job = self.job('FS')
        self.assertEqual((job.epochs, job.batch_size, job.regularizer), (6, 64, .20))
        rng = torch.get_rng_state()
        common = job.initial_suffix_state(VOCAB_SIZE)
        self.assertEqual(tuple(common), SUFFIX_STATE_NAMES)
        models = {arm: self.job(arm).model(VOCAB_SIZE, suffix_state=common) for arm in ADAPTIVE_ARMS}
        standalone = job.model(VOCAB_SIZE)
        different_seed = replace(job, seed=self.reader_seed + 1).model(VOCAB_SIZE)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

        for arm, model in models.items():
            with self.subTest(arm=arm):
                self.assertEqual((model.embed.mode, model.deep.mode), ('signed', 'binary'))
                snapshot = model.state_dict()
                self.assertEqual(set(snapshot), set(PREFIX_STATE_NAMES + SUFFIX_STATE_NAMES))
                self.assertEqual({name for name in dict(model.named_parameters()) if name in PREFIX_STATE_NAMES},
                                 set(PREFIX_PARAMETER_NAMES))
                for name, tensor in snapshot.items():
                    expected = self.source_state[name] if name in PREFIX_STATE_NAMES else common[name]
                    self.assertTrue(torch.equal(tensor, expected), name)
                    self.assertNotEqual(tensor.data_ptr(), expected.data_ptr(), name)
                    self.assertTrue(torch.equal(tensor, standalone.state_dict()[name]), name)
                torch.testing.assert_close(model.deep.theta, torch.full((4,), .4), rtol=0, atol=1e-7)
                self.assertTrue(torch.equal(model.deep.window, torch.full((4,), .25)))
        for name in standalone.state_dict():
            self.assertEqual(len({model.state_dict()[name].data_ptr() for model in models.values()}), 4, name)
        self.assertFalse(torch.equal(standalone.block.qkv.weight, different_seed.block.qkv.weight))

    def test_rejects_invalid_initial_state(self):
        job = self.job('FS')
        with self.assertRaisesRegex(ValueError, 'Unknown adaptive probe arm'):
            replace(job, arm='unknown')
        for source in (replace(self.source_job, embed='magnitude'), replace(self.source_job, deep='signed')):
            with self.assertRaisesRegex(ValueError, 'signed-binary'):
                replace(job, source_job=source)
        prefix = {name: job.source_state[name] for name in PREFIX_STATE_NAMES}
        replace(job, source_state=prefix).model(VOCAB_SIZE)  # A source snapshot needs only the prefix.
        with self.assertRaisesRegex(RuntimeError, 'embed.quantizer.window'):
            replace(job, source_state={name: value for name, value in prefix.items()
                                       if name != PREFIX_WINDOW_NAME}).model(VOCAB_SIZE)
        with self.assertRaisesRegex(RuntimeError, 'embed.quantizer.rho'):
            replace(job, source_state={**prefix, 'embed.quantizer.rho': prefix['embed.quantizer.rho'].double()}
                    ).model(VOCAB_SIZE)
        with self.assertRaisesRegex(ValueError, 'PAD row'):
            replace(job, source_state={**prefix, 'token_embedding.weight': prefix['token_embedding.weight'] + 1}
                    ).model(VOCAB_SIZE)
        common = job.initial_suffix_state(VOCAB_SIZE)
        common['block.ff_norm.bias'].fill_(.5)
        with self.assertRaisesRegex(ValueError, 'canonical PE4 reset'):
            job.model(VOCAB_SIZE, suffix_state=common)

    def test_event_fold_source_codes_and_paired_initial_logits(self):
        raw_source = self.source.embed_spikes(self.ids, self.mask).detach()
        self.assertTrue((raw_source > 0).any())
        self.assertTrue((raw_source < 0).any())
        logits_by_arm = {}
        for arm in ADAPTIVE_ARMS:
            with self.subTest(arm=arm):
                model = self.job(arm).model(VOCAB_SIZE)
                raw, consumer = model.prefix_outputs(self.ids, self.mask)
                queried_raw, events = model.prefix_raw_events(self.ids, self.mask)
                self.assertTrue(torch.equal(raw_source, raw))
                self.assertTrue(torch.equal(raw, queried_raw))
                self.assertTrue(torch.equal(raw.detach().abs(), events))
                self.assertTrue(torch.equal(consumer, raw if arm.endswith('S') else events))
                self.assertTrue(torch.equal(raw != 0, consumer != 0))
                self.assertFalse((consumer[:, ~self.mask] != 0).any())
                self.assertEqual((raw.requires_grad, consumer.requires_grad, events.requires_grad),
                                 (arm.startswith('U'),) * 3)
                self.assertTrue(torch.equal(model.embed_spikes(self.ids, self.mask), consumer))

                prefix_calls, suffix_inputs = [], []
                with model.embed.quantizer.register_forward_hook(lambda _m, _args, out: prefix_calls.append(out)), \
                     model.block.register_forward_pre_hook(lambda _m, args: suffix_inputs.append(args[0])):
                    logits, _, details = model(self.ids, self.mask, details=True)
                self.assertEqual((len(prefix_calls), len(suffix_inputs)), (1, 1))
                self.assertIs(suffix_inputs[0], prefix_calls[0][0 if arm.endswith('S') else 1])
                self.assertTrue(torch.equal(logits, model.from_embed(consumer, self.mask)))
                self.assertTrue(torch.equal(details['embed']['codes'], raw_source))
                logits_by_arm[arm] = logits.detach()
        for frozen, unfrozen in (('FS', 'US'), ('FA', 'UA')):
            self.assertTrue(torch.equal(logits_by_arm[frozen], logits_by_arm[unfrozen]))
        self.assertFalse(torch.equal(logits_by_arm['FS'], logits_by_arm['FA']))

    def _boundary_input(self, model):
        theta = model.embed.theta.detach()
        h = model.embed.window
        row = torch.stack((-theta - 1.25 * h, -theta - .25 * h, -theta, -theta + .25 * h,
                           torch.zeros_like(theta), theta - .25 * h, theta, theta + .25 * h), dim=-1)
        u = row[:, None, None, :].expand(-1, *self.ids.shape, -1).clone().requires_grad_()
        return u, theta[:, None, None, None], h[:, None, None, None]

    def test_routes_have_analytic_threshold_neighborhood_vjps(self):
        # Assert the surrogate analytically, not by finite differences of hard outputs.
        for arm in ('US', 'UA'):
            for mixed in (False, True):
                with self.subTest(arm=arm, mixed=mixed):
                    model = self.job(arm).model(VOCAB_SIZE)
                    rho = model.embed.quantizer.rho
                    u, theta, h = self._boundary_input(model)
                    valid = self.mask[None, :, :, None]
                    w = torch.arange(1, u.numel() + 1, dtype=u.dtype).reshape_as(u) / u.numel()
                    with patch.object(model, '_embed_u', return_value=u):
                        if mixed:
                            raw, events = model.prefix_raw_events(self.ids, self.mask)
                            gs, ge = -.33 * w, w + .25
                            scalar = (gs * raw + ge * events).sum()
                        else:
                            raw, consumer = model.prefix_outputs(self.ids, self.mask)
                            gs, ge = (w, torch.zeros_like(w)) if arm == 'US' else (torch.zeros_like(w), w)
                            scalar = (w * consumer).sum()
                    raw_expected = torch.tensor([-1, -1, 0, 0, 0, 0, 0, 1], dtype=u.dtype) * valid
                    self.assertTrue(torch.equal(raw, raw_expected.expand_as(raw)))

                    du, drho = torch.autograd.grad(scalar, (u, rho))
                    detached = u.detach()
                    kp = (1 - (detached - theta).abs() / h).clamp_min(0) / h
                    kn = (1 - (-detached - theta).abs() / h).clamp_min(0) / h
                    pos, neg = kp * (gs + ge) * valid, kn * (ge - gs) * valid
                    torch.testing.assert_close(du, pos - neg)
                    torch.testing.assert_close(drho, -(pos + neg).sum(dim=(1, 2, 3)) * rho.detach().sigmoid())
                    self.assertFalse((du[:, ~self.mask] != 0).any())
                    if not mixed:
                        # Silent inside-threshold samples still propagate; abs(raw) would kill these.
                        self.assertTrue((du[:, self.mask, 3] != 0).all())
                        self.assertTrue((du[:, self.mask, 5] > 0).all())
                        self.assertTrue(((du[:, self.mask, 3] > 0) == (arm == 'US')).all())

    def test_rate_loss_and_update_permissions(self):
        for arm in ADAPTIVE_ARMS:
            with self.subTest(arm=arm):
                model = self.job(arm).model(VOCAB_SIZE)
                before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
                unfrozen = arm.startswith('U')
                names = dict(model.named_parameters())
                expected = {name for name in names if unfrozen or name not in PREFIX_PARAMETER_NAMES}
                self.assertEqual({name for name, p in names.items() if p.requires_grad}, expected)
                group_by_param = {id(p): group['weight_decay'] for group in model.optimizer_groups()
                                  for p in group['params']}
                self.assertEqual(set(group_by_param), {id(names[name]) for name in expected})
                if unfrozen:
                    for name in PREFIX_PARAMETER_NAMES:
                        self.assertEqual(group_by_param[id(names[name])], .01 if name.endswith('.weight') else 0.)
                self.assertEqual(group_by_param[id(model.deep.rho)], 0.)

                # Report only: calibrate is a protocol no-op and does not consult samples.
                report = model.calibrate(None, None)
                self.assertTrue(torch.equal(report['deep']['window'], torch.full((4,), .25)))
                for name, tensor in model.state_dict().items():
                    self.assertTrue(torch.equal(tensor, before[name]), name)

                embed_outputs, deep_outputs = [], []
                with model.embed.quantizer.register_forward_hook(lambda _m, _args, out: embed_outputs.append(out)), \
                     model.deep.register_forward_hook(lambda _m, _args, out: deep_outputs.append(out)):
                    logits, loss, details = model(self.ids, self.mask, details=True)
                raw, embed_events, _ = embed_outputs[0]
                deep_events = deep_outputs[0][1]
                valid = self.mask.sum()
                for site, events in (('embed', embed_events), ('deep', deep_events)):
                    stats = details[site]
                    self.assertEqual(stats['denominator'], valid)
                    self.assertTrue(torch.equal(stats['event'], stats['pos'] + stats['neg']))
                    self.assertTrue(torch.equal(stats['event'].sum(1), events.detach().sum(dim=(1, 2, 3))))

                def rate_from_counts(site):
                    return (details[site]['event'].sum(1) / (valid * model.width) - RATE_TARGET).abs().mean()

                rate_expected = rate_from_counts('deep') + rate_from_counts('embed') if unfrozen else rate_from_counts('deep')
                torch.testing.assert_close(loss, rate_expected, atol=0, rtol=0)
                ce = F.cross_entropy(logits, self.labels)
                if unfrozen:
                    from_ce = torch.autograd.grad(ce, [names[name] for name in PREFIX_PARAMETER_NAMES], retain_graph=True)
                    for name, grad in zip(PREFIX_PARAMETER_NAMES, from_ce, strict=True):
                        self.assertTrue(torch.count_nonzero(grad).item(), name)
                    # Removing the deep term leaves an embed-rate gradient only on native events.
                    only_embed = loss - _rate_loss(deep_events, valid)
                    gs, ge = torch.autograd.grad(only_embed, (raw, embed_events), retain_graph=True, allow_unused=True)
                    self.assertTrue(gs is None or not torch.count_nonzero(gs).item())
                    expected_ge, = torch.autograd.grad(_rate_loss(embed_events, valid), embed_events, retain_graph=True)
                    torch.testing.assert_close(ge, expected_ge, atol=0, rtol=0)
                    self.assertTrue(torch.count_nonzero(ge).item())

                optimizer = torch.optim.AdamW(model.optimizer_groups(), lr=3e-4, foreach=False, fused=False)
                (ce + self.job(arm).regularizer * loss).backward()
                for name in PREFIX_PARAMETER_NAMES:
                    grad = names[name].grad
                    if unfrozen:
                        self.assertTrue(torch.isfinite(grad).all(), name)
                        self.assertTrue(torch.count_nonzero(grad).item(), name)
                    else:
                        self.assertIsNone(grad, name)
                self.assertTrue(torch.count_nonzero(model.deep.rho.grad).item())
                optimizer.step()
                self.assertFalse(torch.equal(model.deep.rho, before['deep.rho']))
                self.assertFalse(torch.count_nonzero(model.token_embedding.weight[0]).item())
                for name in (PREFIX_WINDOW_NAME, 'deep.window'):
                    self.assertTrue(torch.equal(model.state_dict()[name], before[name]), name)
                for name in PREFIX_PARAMETER_NAMES:
                    self.assertEqual(torch.equal(model.state_dict()[name], before[name]), not unfrozen, name)

    def test_frozen_arms_reproduce_pe4_forward_exactly(self):
        for arm, pe4_arm in (('FS', 'signed'), ('FA', 'abs')):
            with self.subTest(arm=arm):
                model = self.job(arm).model(VOCAB_SIZE)
                pe4 = ProbeJob(self.source_job, self.source_state, pe4_arm, self.reader_seed).model(VOCAB_SIZE)
                for name, value in pe4.state_dict().items():
                    self.assertTrue(torch.equal(model.state_dict()[name], value), name)
                seen_grad_mode = []
                with model.embed.quantizer.register_forward_pre_hook(
                        lambda *_: seen_grad_mode.append(torch.is_grad_enabled())):
                    logits, rate, details = model(self.ids, self.mask, details=True)
                self.assertEqual(seen_grad_mode, [False])
                legacy_logits, legacy_rate, legacy_details = pe4(self.ids, self.mask, details=True)
                self.assertTrue(torch.equal(logits, legacy_logits))
                self.assertTrue(torch.equal(rate, legacy_rate))
                for site in ('embed', 'deep'):
                    for name, tensor in details[site].items():
                        self.assertTrue(torch.equal(tensor, legacy_details[site][name]), (site, name))


if __name__ == '__main__':
    unittest.main()
