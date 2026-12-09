import hashlib
from types import SimpleNamespace
import unittest

from polarenc.pilot import digest_object
from polarenc.source_domain_analysis import analyze_positive_counts
from polarenc.source_domain_gate import APPROVAL, BUDGET, COMMITMENT, COMMITMENT_FIELDS, EVIDENCE, RELEASE, authorization
from polarenc.source_domain_prepare import _records


def _fixture():
    protocol = b'fixed synthetic holdout protocol'
    proof = {k:k.encode() for k in EVIDENCE}
    panel = dict(kind=COMMITMENT, panel_id='test', snapshot_url='https://example.invalid/releases/fixed',
                 snapshot_version='test', custodian_id='test-custody', eligible_counts={'0':5000,'1':4800},
                 sample_counts={'0':4000,'1':4000}, prior_project_use_excluded=True, rights_reviewed=True,
                 scope='metadata-only-embargoed', release_policy=RELEASE)
    panel.update({k:'a'*64 for k in COMMITMENT_FIELDS if k.endswith('_sha256')})
    panel.update({f'{k}_evidence_sha256':hashlib.sha256(proof[k]).hexdigest() for k in EVIDENCE})
    panel['holdout_protocol_sha256'] = hashlib.sha256(protocol).hexdigest()
    approval=dict(kind=APPROVAL,revision='fake-unit-test',scope='formal-training-only-no-panel-release',
                  authority_ref='synthetic-only',prepared_digest='b'*64,panel_commitment_sha256=digest_object(panel),
                  holdout_protocol_sha256=panel['holdout_protocol_sha256'],max_active_seconds=BUDGET)
    return approval,panel,protocol,proof


class TestSourceDomainPreparation(unittest.TestCase):
    def test_authorization_binds_scope_receipts_and_prepared_digest(self):
        a,p,o,e=_fixture()
        validate=lambda a,p,e,o=o:authorization(a,p,protocol_bytes=o,evidence_bytes=e,prepared_digest='b'*64)
        got=validate(a,p,e)
        self.assertEqual(got['approval_sha256'],digest_object(a))
        self.assertNotIn('snapshot_url',got)
        for tweak in (dict(scope='train-and-release'),dict(prepared_digest='c'*64),dict(max_active_seconds=BUDGET+1)):
            with self.assertRaises(ValueError): validate(dict(a,**tweak),p,e)
        with self.assertRaises(ValueError): validate(a,p,dict(e,embargo=b'amended'))
        with self.assertRaises(ValueError): validate(a,p,e,b'amended')
        q=dict(p,rights_reviewed=False)
        with self.assertRaises(ValueError): validate(dict(a,panel_commitment_sha256=digest_object(q)),q,e)

    def test_canonical_shared_vocab_is_by_numeric_id(self):
        b=SimpleNamespace(fingerprint='x',metadata={},vocab={'word':2,'<pad>':0,'<unk>':1})
        a=SimpleNamespace(fingerprint='y',metadata={},vocab={'<pad>':0,'<unk>':1,'word':2})
        self.assertEqual(_records({'sst2':a,'amazon':b})['vocab_sha256'],
                         digest_object([('<pad>',0),('<unk>',1),('word',2)]))
        b.vocab['word']=3
        with self.assertRaises(ValueError): _records({'sst2':a,'amazon':b})

    def test_change_positive_recall_is_paired_and_not_due_to_signed_drop(self):
        two = {'sst2/MB':2000,'sst2/SB':2500,'amazon/MB':2600,'amazon/SB':2700}
        res=analyze_positive_counts(dict.fromkeys(range(10),two),n_positive=4000,matched_exposure=True,readable=True)
        self.assertEqual(res['primary']['mean_pp'],-10.)
        self.assertEqual(res['arm_values']['sst2/MB']['mean_tpr_percent'],50.)
        self.assertTrue(res['mb_improvement_with_control'])
        two.update({'amazon/MB':2000,'amazon/SB':2100})
        res=analyze_positive_counts(dict.fromkeys(range(10),two),n_positive=4000,matched_exposure=True,readable=True)
        self.assertEqual(res['primary']['mean_pp'],-10.)
        self.assertFalse(res['mb_improvement_with_control'])
