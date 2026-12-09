"""Synthetic dev-gate and signed classifier integration checks; no official corpus."""

from hashlib import sha256
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import torch
from polarenc import runner
from polarenc.data import normalize

from polarattn import dev, dev_panel
from polarattn.model import PAClassifier
from polarattn.pilot_protocol import digest


_RAW = b'sentence\tlabel\r\n"One Two"\t0\r\none three\t1\r\n!\t1\r\n'
_REG = {'member': dev_panel.MEMBER, 'raw_sha256': sha256(_RAW).hexdigest(), 'n': 3, 'class_counts': [1, 2]}


class DevTest(TestCase):
    def panel(self):
        vocab = {'<pad>': 0, '<unk>': 1, 'one': 2, '"': 3, '!': 4}
        return dev_panel.encode_panel(_RAW, _REG, vocab, 2, {normalize('ONE THREE'), normalize('"one different"')})

    def test_member_only_and_exact_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'toy.zip'
            with ZipFile(p, 'w') as z:
                z.writestr('SST-2/dev.tsv', _RAW)
                z.writestr('SST-2/test.tsv', 'synthetic sentinel')
            original = ZipFile.open
            with patch.object(ZipFile, 'open', autospec=True, side_effect=original) as spy:
                self.assertEqual(dev_panel._read_member(p, _REG), _RAW)
                match = spy.call_args.args[1]
                self.assertEqual(match.filename, dev_panel.MEMBER)
                self.assertEqual(spy.call_count, 1)
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                dev_panel._read_member(p, {**_REG, 'raw_sha256': '0' * 64})
            with self.assertRaisesRegex(ValueError, 'committed dev member'):
                dev_panel._read_member(p, {**_REG, 'member': 'SST-2/test.tsv'})

    def test_preserve_order_and_overlap_before_encoding(self):
        panel, x, mask = self.panel()
        self.assertEqual(panel['rows'], [[2, 0, False], [3, 1, True], [4, 1, False]])
        self.assertEqual(panel['matched_normalized_texts'], 1)
        self.assertEqual((x.tolist(), mask.tolist()), ([[3, 2], [2, 1], [4, 0]], [[True, True], [True, True], [True, False]]))
        dev._check_panel(panel, {'registry': _REG})
        with self.assertRaisesRegex(ValueError, 'row count'):
            dev_panel.encode_panel(_RAW, {**_REG, 'n': 2}, {}, 2, set())

    def test_prediction_ties_and_stable_metrics(self):
        panel, _, _ = self.panel()
        rows = [[2, 0, 0., 0., 0], [3, 1, 1., 1., 0], [4, 1, -1000., 1000., 1]]
        dev_panel.check_rows(rows, panel)
        self.assertEqual(dev_panel.counts(rows)['auroc'], .75)
        self.assertEqual(dev_panel.counts(rows)['class_recall'], [1., .5])
        self.assertAlmostEqual(dev_panel.counts(rows)['nll'], 0.46209812037329684)
        self.assertIsNone(dev_panel.counts(rows[1:])['auroc'])
        self.assertIsNone(dev_panel.counts([])['accuracy'])
        with self.assertRaisesRegex(ValueError, 'row 2'):
            dev_panel.check_rows(rows[::-1], panel)

    def test_infer_is_atomic_at_a_cell_boundary_and_uses_details(self):
        panel, x, mask = self.panel()
        job = SimpleNamespace(batch_size=2, model=lambda n: PAClassifier(
            n, qk_mode='signed', mapping='pow2_l1', width=8, heads=2, steps=2, max_len=2, ff_width=8))
        weights = job.model(5).state_dict()
        stop = iter([False, True])
        self.assertIsNone(dev_panel.infer(job, 5, weights, torch.device('cpu'), panel, x, mask, lambda: next(stop)))
        unit = dev_panel.infer(job, 5, weights, torch.device('cpu'), panel, x, mask, lambda: False)
        self.assertEqual(unit['counts']['n'], 3)
        self.assertEqual(unit['quantizers']['q']['denominator'], [[20, 20], [20, 20]])
        self.assertEqual(unit['mixing']['legal_pairs'], [[9, 9], [9, 9]])
        self.assertEqual([r[:2] for r in unit['rows']], [r[:2] for r in panel['rows']])

    def test_open_gate_requires_exact_approval_and_checkpoint_preflight(self):
        cell, cert = {'seed': 0, 'arm': 'a'}, {'trial': 'certificate'}
        body = {'kind': dev.VERSION, 'active_budget_seconds': 14_400, 'cells': [cell]}
        plan = {**body, 'plan_id': digest(body)}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory, training = root / 'score', root / 'train'
            directory.mkdir()
            train = {'runtime': {}, 'fit': {'role': 'formal'}}
            runner.atomic_json(directory / 'plan.json', plan)
            with (patch.object(dev_panel, '_read_member') as opener,
                  patch.object(dev, '_training', return_value=(train, {'certificates': [cert]})) as certified,
                  patch.object(dev, '_plan', return_value=plan), patch.object(dev, 'runtime_binding', return_value={}),
                  patch.object(dev, 'fitting_data'), patch.object(dev, 'data_binding', return_value={'formal_train_rows_for_cost_only': 1}),
                  patch.object(dev, '_checkpoint', side_effect=ValueError('no complete state')) as checkpoint):
                keywords = {'train_tsv': root / 'train.tsv', 'archive': root / 'no-such.zip'}
                with self.assertRaisesRegex(ValueError, 'exact prepared'):
                    dev.score(directory, training, None, approve_plan='wrong', **keywords)
                certified.assert_not_called()
                self.assertFalse((directory / 'budget.json').exists())
                with self.assertRaisesRegex(ValueError, 'no complete state'):
                    dev.score(directory, training, None, approve_plan=plan['plan_id'], **keywords)
                checkpoint.assert_called_once_with(training, train, cell, cert, validate=True)
                opener.assert_not_called()
                self.assertFalse((directory / 'panel.json').exists())
                self.assertEqual(runner.read_json(directory / 'status.json')['status'], 'interrupted')
