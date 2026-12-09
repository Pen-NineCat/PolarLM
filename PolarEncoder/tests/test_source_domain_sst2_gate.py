import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from polarenc.source_domain_sst2_gate import PREPARED, REVISION, TARGET, authorize, main, training_binding


class TestSST2ExplorationGate(unittest.TestCase):
    def test_historical_target_binds_right_counts_and_scope(self):
        b = training_binding()
        self.assertEqual(TARGET['label_counts'], {'0':428,'1':444})
        granted = authorize(dict(b, authority_ref='synthetic-unit-test'))
        self.assertEqual(granted['panel_commitment_sha256'], b['historical_target_digest'])
        self.assertEqual(granted['prepared_digest'], PREPARED)
        self.assertNotIn('member', granted)
        for fields in ({}, {'kind':'pe8-formal-training-approval-v1'}, {'historical_target_digest':'b'*64},
                       {'scope':'training-and-evaluation'}, {'implementation_digest':'b'*64}, {'max_active_seconds':18000.0}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                authorize(dict(b, **fields) if not fields else (b | {'authority_ref':'synthetic'} | fields))

    def test_cli_checks_authority_and_passes_only_opaque_keys(self):
        with TemporaryDirectory() as dir_, patch('polarenc.source_domain_formal.train_matrix') as mock:
            root=Path(dir_); prepared=root/'prepared'; prepared.mkdir()
            approval=root/'approval.json'; out=root/'out'
            opts=['train','--directory',str(out),'--approval',str(approval),'--prepared',str(prepared)]
            approval.write_text('{}',encoding='utf-8')
            with self.assertRaises(ValueError): main(opts)
            mock.assert_not_called()
            approval.write_text(json.dumps(dict(training_binding(),authority_ref='synthetic-only')),encoding='utf-8')
            mock.return_value=dict(status='mocked',complete_cells=0,total_cells=40)
            main(opts)
            args, _ = mock.call_args.args
            expected = mock.call_args.kwargs['authorization']
            self.assertEqual(set(vars(args)), {'directory','prepared','device','minutes','resume'})
            self.assertEqual(expected['revision'], REVISION)
            self.assertFalse(out.exists())
