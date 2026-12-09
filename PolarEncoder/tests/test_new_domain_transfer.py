from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from polarenc.data import DataSplit
from polarenc.new_domain_transfer import _run
from polarenc.runner import atomic_json, read_json


class TestNewDomainTransfer(unittest.TestCase):
    def test_two_domains_complete_and_resume_without_forward(self):
        ids = torch.tensor([4, 8, 17, 20])
        panel = DataSplit(ids, torch.ones((4, 1), dtype=torch.long), torch.ones((4, 1), dtype=torch.bool),
                          torch.tensor([0, 1, 0, 1]))
        cells = {}
        for i in range(10):
            for arm in ('MB', 'SB'):
                job = SimpleNamespace(batch_size=2)
                cells[i, arm] = (job, f'seed-{i}/{arm}', {'identity': f'{i}/{arm}', 'best_epoch': 6,
                                                        'checkpoint_sha256': 'x'})
        ctx = ('cpu', SimpleNamespace(vocab={}, train=panel), cells, {'stage': 'test'})
        loaded = (panel, {'n': 4, 'label_counts': {'0': 2, '1': 2}})
        mod = 'polarenc.new_domain_transfer.'
        stop = SimpleNamespace(requested=False)
        with (TemporaryDirectory() as tmp, patch(mod + '_context', return_value=ctx),
              patch(mod + 'load_amazon', return_value=loaded), patch(mod + 'load_tweet', return_value=loaded),
              patch(mod + '_exact_input_overlap', return_value=0), patch(mod + '_verified_checkpoint'),
              patch(mod + 'best_model') as model, patch(mod + 'score_margins', return_value=[-1, 1, -1, 1]) as infer,
              patch('builtins.print')):
            root = Path(tmp)
            args = SimpleNamespace(directory=root, source=root/'source', minutes=None, amazon='a', tweet='t')
            self.assertEqual(_run(args, stop)['completed_cells'], 40)
            self.assertEqual(model.call_count, 20)
            self.assertEqual(infer.call_count, 40)
            before = (root/'summary.json').read_bytes()
            self.assertEqual(_run(args, stop)['status'], 'complete')
            self.assertEqual(infer.call_count, 40)
            self.assertEqual((root/'summary.json').read_bytes(), before)
            path = root/'tweet'/'seed-00'/'MB'/'margins.json'
            record = read_json(path)
            record['metadata']['domain'] = 'amazon'
            atomic_json(path, record)
            with self.assertRaises(ValueError):
                _run(args, stop)
