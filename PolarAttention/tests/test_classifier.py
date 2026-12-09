"""PA0 classifier invariants on the locked synthetic fitting side."""

from __future__ import annotations

import unittest

import torch
from polarenc.runner import configure_device

from polarattn.fixture_train import FixtureJob
from polarattn.fixtures import ARMS, fit_fixture


class ClassifierAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_device('cpu')

    def test_fitting_pool_and_masks(self):
        fixture = fit_fixture()
        self.assertEqual(fixture.train.ids.tolist(), [101, 102, 103])
        self.assertEqual(fixture.calibration.ids.tolist(), [104, 105, 106, 107])
        self.assertEqual(fixture.valid.ids.tolist(), [201, 202, 203, 204, 205, 206])
        self.assertEqual(fixture.vocab, {'<pad>': 0, '<unk>': 1, 'haze': 2, 'light': 3, 'warm': 4, 'cold': 5})
        self.assertEqual(fixture.train.tokens[0].tolist(), [4, 3, 0, 0, 0, 0, 0, 0])
        self.assertEqual(fixture.valid.tokens[3, :2].tolist(), [1, 5])
        self.assertEqual(fixture.valid.tokens[4].tolist(), [1, 0, 0, 0, 0, 0, 0, 0])
        self.assertTrue(torch.equal(fixture.valid.mask, fixture.valid.tokens != 0))
        self.assertEqual(fixture.fingerprint, fit_fixture().fingerprint)

    def test_common_parameters_and_calibration(self):
        data = fit_fixture()
        models, reports, snapshot = {}, {}, None
        for mode, mapping in ARMS:
            with self.subTest(mode=mode, mapping=mapping):
                torch.manual_seed(700)
                arm = FixtureJob(700, mode, mapping).model(data.vocab_size)
                state = arm.state_dict()
                if snapshot is None:
                    snapshot = {k: v.clone() for k, v in state.items()}
                for key in state:
                    self.assertTrue(torch.equal(snapshot[key], state[key]), key)
                self.assertEqual(len(snapshot) - len(state), 4 if mode == 'continuous' else 0)
                rng = torch.get_rng_state().clone()
                rep = arm.calibrate(data.calibration.tokens, data.calibration.mask, 2)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                models[mode, mapping], reports[mode, mapping] = arm, rep

        n_params = {key: sum(x.numel() for x in model.parameters()) for key, model in models.items()}
        self.assertEqual(len({n_params[key] for key in models if key[0] != 'continuous'}), 1)
        self.assertEqual(n_params['binary', 'pow2_l1'] - n_params['continuous', 'softmax'], 2 * 2 * 2)
        sign = reports['signed', 'pow2_l1']
        for mode, mapping in ARMS:
            rep = reports[mode, mapping]
            self.assertTrue(torch.equal(rep['embed']['theta'], sign['embed']['theta']))
            self.assertTrue(torch.equal(rep['deep']['window'], sign['deep']['window']))
            for j in ('q', 'k'):
                if mode == 'continuous':
                    self.assertIsNone(rep['attention'][j])
                else:
                    self.assertTrue(torch.equal(rep['attention'][j]['window'], sign['attention'][j]['window']))
                    if mode in ('signed', 'magnitude'):
                        self.assertTrue(torch.equal(rep['attention'][j]['theta'], sign['attention'][j]['theta']))
                        self.assertTrue(torch.equal(rep['attention'][j]['event'], sign['attention'][j]['event']))

    def test_replay_mask_and_diagnostics(self):
        data = fit_fixture()
        torch.manual_seed(701)
        model = FixtureJob(701, 'signed', 'pow2_l1').model(data.vocab_size)
        model.calibrate(data.calibration.tokens, data.calibration.mask, 4)
        model.eval()
        x, mask = data.valid.tokens[:2], data.valid.mask[:2]
        rng = torch.get_rng_state().clone()
        logits, penalty, details = model(x, mask, details=True)
        plain = model(x, mask)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(logits, plain[0]))
        self.assertTrue(torch.equal(penalty, plain[1]))
        diag = details['attention']
        expected, _ = model.block.attn.mix(diag['q'], diag['k'], diag['v'], mask, causal=False)
        self.assertTrue(torch.equal(expected, diag['context']))
        self.assertFalse(diag['q'].requires_grad)
        torch.testing.assert_close(model(x[:, :2], mask[:, :2])[0], logits, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(model(x.masked_fill(~mask, -123), mask)[0], logits, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(model(x[:1], mask[:1])[0], logits[:1], atol=1e-5, rtol=1e-5)
        with self.assertRaises(ValueError):
            model(x, torch.zeros_like(mask))
        (logits.square().mean() + penalty).backward()
        for tensor in (model.embed.rho.grad, model.deep.rho.grad, model.block.attn.qkv.weight.grad):
            self.assertIsNotNone(tensor)
            self.assertTrue(torch.isfinite(tensor).all().item())
            self.assertGreater(tensor.abs().sum().item(), 0.0)
        self.assertTrue(torch.equal(model.token_embedding.weight.grad[0], torch.zeros(model.width)))

    def test_causal_prefix_token_features(self):
        data = fit_fixture()
        for mode, mapping in [('signed', 'pow2_l1'), ('signed', 'max_gap2'), ('continuous', 'softmax')]:
            with self.subTest(mode=mode, mapping=mapping), torch.no_grad():
                torch.manual_seed(700)
                model = FixtureJob(700, mode, mapping).model(data.vocab_size)
                model.calibrate(data.calibration.tokens, data.calibration.mask)
                x = torch.tensor([[2, 3, 4, 5, 1]])
                y = torch.tensor([[2, 3, 4, 1, 3]])
                m = torch.ones_like(x, dtype=torch.bool)
                full = model.token_features(x, m, causal=True)
                other = model.token_features(y, m, causal=True)
                self.assertTrue(torch.equal(full[:, :, :3], other[:, :, :3]))
                for stop in range(1, x.shape[1] + 1):
                    pre = model.token_features(x[:, :stop], m[:, :stop], causal=True)
                    self.assertTrue(torch.equal(pre, full[:, :, :stop]))


if __name__ == '__main__':
    unittest.main()
