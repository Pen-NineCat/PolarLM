from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from polarenc.data import DataSplit
from polarenc.runner import Job, Stop, read_checkpoint, read_json
from polarenc.source_domain_pilot import DOMAINS, _finish, _initial_hash, _sha_file


class TestSourceDomainPilot(unittest.TestCase):
    def test_four_cells_share_raw_initialization_and_first_really_resumes(self):
        jobs = {a: Job(seed=0, regularizer=.20, embed=mode, epochs=2, batch_size=2,
                       width=8, steps=2, max_len=4, heads=2, ff_width=16)
                for a, mode in (('MB', 'magnitude'), ('SB', 'signed'))}

        def split(n, start):
            seqs = [[2 + i % 3, 2 + i % 4, 7, 0] for i in range(n)]
            tokens = torch.tensor(seqs, dtype=torch.long)
            return DataSplit(torch.arange(start, start + n), tokens, tokens.ne(0), torch.arange(n) % 2)

        bundles = {d: SimpleNamespace(train=split(8, 0), valid=split(4, 11), calibration=split(4, 21), vocab_size=8)
                   for d in DOMAINS}
        self.assertEqual(len({_initial_hash(job, bundles[d]) for job in jobs.values() for d in DOMAINS}), 1)
        module = 'polarenc.source_domain_pilot.'
        with TemporaryDirectory() as temp, patch(module + 'JOBS', jobs), patch(
            module + '_make_plan', return_value=(bundles, 'frozen')), patch('builtins.print'):
            root = Path(temp)
            args = SimpleNamespace(directory=root, device='cpu', resume=False, minutes=None)
            stop = Stop()
            self.assertEqual(_finish(args, stop)['status'], 'forced_pause_after_one_step')
            proof = read_json(root / 'forced-pause.json')
            first = root / 'sst2' / 'MB'
            record = read_checkpoint(first, proof['identity'])
            self.assertEqual((record['completed_steps'], record['next_batch']), (1, 1))
            self.assertEqual(_sha_file(first / 'resume.pt', lambda: False), proof['checkpoint_sha256'])
            self.assertEqual(_finish(args, stop)['status'], 'forced_pause_after_one_step')
            args.resume = True
            self.assertEqual(_finish(args, stop)['status'], 'pilot_complete')
            result = read_json(root / 'summary.json')
            self.assertEqual(len(result['results']), 4)
            self.assertEqual({x['audit']['completed_steps'] for x in result['results'].values()}, {8})
            self.assertFalse(result['formal_training_authorized'])
            self.assertEqual(read_json(root / 'forced-pause.json'), proof)
