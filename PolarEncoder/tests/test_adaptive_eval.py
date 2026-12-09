import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from polarenc.adaptive_eval import _sealed_cell, _selection, summarize
from polarenc.adaptive_probe_analysis import ARMS, SEEDS
from polarenc.pilot import digest_object


class TestAdaptiveEval(unittest.TestCase):
    def test_selection_is_polarity_balanced_and_consistent(self):
        rows = {k: SimpleNamespace(split='valid', prompt=p, context=y)
                for k,p,y in [('A','a_comma_b','afraid'), ('B','b','joyful'), ('C','c','faithful'), ('D',' ','joyful')]}
        with patch('polarenc.adaptive_eval.custody.N_PER_CLASS', 1):
            result, counts = _selection(rows)
        self.assertEqual(counts, {'0': 1, '1': 1})
        self.assertEqual(result, [(b'valid:A', 0, 'a,b'), (b'valid:B', 1, 'b')])

    @unittest.skipUnless(os.name == 'nt', 'Windows DPAPI')
    def test_private_resume_protects_scores_checks_identity(self):
        with TemporaryDirectory() as temp:
            path = Path(temp).resolve()/'staged.dpapi'
            source = {'margins': [321.7654, 0.]}
            _sealed_cell(path, {'seed': 1}, source)
            self.assertNotIn(b'321.7654', path.read_bytes())
            self.assertEqual(_sealed_cell(path, {'seed': 1}), source)
            with self.assertRaises(ValueError):
                _sealed_cell(path, {'seed': 2})

    def test_release_requires_all_states_and_records_paired_wins(self):
        labels=np.array([0,0,1,1]); internal={'controlled': {'best':True,'final':True},'fs_readable':True}
        site=dict(rates=[.2],pos=[1],neg=[1]); activity=dict(denominator_per_slot=10,sites={'embed':site,'deep':site})
        votes={'FS':[-1,1,2,1], 'FA':[-1,1,-1,1], 'US':[-1,1,2,1], 'UA':[-2,-1,1,1]}
        def row(m): return dict(margins=m, activity=activity, argmax_sha256=digest_object([int(x>0) for x in m]))
        all_states={stage:{s:{a:row(votes[a]) for a in ARMS} for s in SEEDS} for stage in ('best','final')}
        with patch('polarenc.adaptive_eval.N', 4):
            z=summarize(all_states,labels,internal)
            self.assertEqual(z['best']['metrics']['FA']['accuracy'],.5)
            self.assertEqual(z['final']['rows'][0]['wins']['UA/FA'],{'first_only':2,'second_only':0})
            all_states['final'][4].pop('UA')
            with self.assertRaisesRegex(ValueError,'partial'):
                summarize(all_states,labels,internal)
