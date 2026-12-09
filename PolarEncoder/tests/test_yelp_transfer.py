from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from polarenc import yelp_transfer as e
from polarenc.runner import Stop


class TransferTest(unittest.TestCase):
    def test_bad_checkpoint_gate_never_reads_external_panel(self):
        args = SimpleNamespace(minutes=None)
        with (patch.object(e, '_context', side_effect=ValueError('bad checkpoint')),
              patch.object(e, 'load_yelp') as load):
            with self.assertRaisesRegex(ValueError, 'bad checkpoint'):
                e._run(args, Stop())
            load.assert_not_called()

    def test_freeze_precedes_panel_load(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            args = SimpleNamespace(minutes=None, directory=d, archive=d / 'not-opened')
            data = SimpleNamespace(vocab={})
            p = {'stage': e.STAGE, 'cells': 'fixture'}

            def mock_load(*args, **kw):
                self.assertEqual(e.read_json(d/'plan.json'), p)
                return None

            with (patch.object(e, '_context', return_value=('cpu', data, {}, p)),
                  patch.object(e, 'load_yelp', side_effect=mock_load)):
                self.assertEqual(e._run(args, Stop())['status'], 'paused_preparing_panel')

    def test_margin_extraction_keeps_order_and_can_stop(self):
        split = SimpleNamespace(labels=torch.tensor([0, 1, 1]), tokens=torch.tensor([[2], [4], [3]]),
                                mask=torch.ones((3, 1), dtype=torch.bool))

        def fake(ids, mask):
            return torch.cat((ids + 1, 2 * ids), dim=1).float(), None

        self.assertEqual(e.score_margins(fake, split, 2, 'cpu', lambda: False), [1., 3., 2.])
        polls = iter([False, True])
        self.assertIsNone(e.score_margins(fake, split, 2, 'cpu', lambda: next(polls)))

    def test_commits_and_reloads_model_metrics_without_second_forward(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            args = SimpleNamespace(minutes=None, directory=d, archive=d / 'fixture')
            panel = SimpleNamespace(labels=torch.arange(38000) % 2, ids=torch.arange(38000))
            data = SimpleNamespace(vocab={}, train=None)
            cell = e.Cell(SimpleNamespace(batch_size=64), d/'source', 'id', 'sha', 6)
            context = ('cpu', data, {(0, 'k0'): cell}, {'stage': e.STAGE})
            with (patch.object(e, 'SEEDS', (0,)), patch.object(e, 'ARMS', ('k0',)),
                  patch.object(e, '_context', return_value=context),
                  patch.object(e, '_exact_input_overlap', return_value=0),
                  patch.object(e, 'load_yelp', return_value=(panel, {})),
                  patch.object(e, '_verified_checkpoint'), patch.object(e, 'best_model'),
                  patch.object(e, 'score_margins', return_value=[-1., 1.] * 19000) as forward,
                  patch.object(e, '_report', return_value={'ok': True})):
                first = e._run(args, Stop())
                second = e._run(args, Stop())
            self.assertEqual(first, second)
            self.assertEqual(first['status'], 'complete')
            self.assertEqual(first['completed_cells'], 1)
            self.assertEqual(forward.call_count, 1)
            self.assertTrue((d / 'seed-00' / 'k0' / 'margins.json').is_file())

    def test_report_keeps_primary_and_auxiliary_distinct(self):
        def cell(correct):
            return dict(accuracy=correct / 38000, roc_auc=.8, nll=.4, correct=correct,
                        correct_by_label={'0': 11000, '1': correct - 11000}, predicted_positive=18000, n=38000)
        counts = (24000, 24800, 25800, 25900, 26700, 26300)
        data = {(s, a): cell(c+s) for s in e.SEEDS for a,c in zip(e.ARMS, counts, strict=True)}
        report = e._report(data)
        a, b = report['contrasts']['k4-k0'], report['contrasts']['SB-MB']
        self.assertEqual(a['role'], 'primary')
        self.assertEqual(a['accuracy_decision'], 'practical_advantage')
        self.assertEqual(b['accuracy_decision'], 'reverse_advantage')
        self.assertTrue(report['mb_not_practically_worse'])
        self.assertTrue(report['k2_not_practically_worse'])
        self.assertEqual(report['strictly_increasing_seeds'], 10)
        self.assertEqual(e._decision([.5, 2]), 'inconclusive')
        self.assertEqual(e._decision([-.5, .5]), 'inconclusive')


if __name__ == '__main__':
    unittest.main()
