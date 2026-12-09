from copy import deepcopy
import hashlib
import unittest

from polarenc.adaptive_formal_gate import (APPROVAL_KIND, PANEL_FIELDS, PANEL_KIND, RELEASE_POLICY, SMOKE_DIGEST,
                                           SOURCE_DIGEST, validate_approval)
from polarenc.pilot import digest_object


def fixture():
    protocol = b'Only a synthetic protocol; not a real approval.'
    pin = hashlib.sha256(protocol).hexdigest()
    panel = dict(kind=PANEL_KIND, panel_id='synthetic', custodian_id='synthetic-custodian',
                 snapshot_url='https://example.invalid/synthetic', snapshot_version='0.0-fake',
                 eligible_counts={'0': 4123, '1': 5678}, sample_counts={'0': 4000, '1': 4000},
                 independence_and_rights_verified=True, scope='metadata-only-embargoed', release_policy=RELEASE_POLICY)
    panel.update({k: 'a'*64 for k in PANEL_FIELDS if k.endswith('_sha256')})
    panel['holdout_protocol_sha256'] = pin
    approval = dict(kind=APPROVAL_KIND, revision='synthetic-v1', authority_ref='Synthetic unit-test record',
                    scope='formal-training-only-no-panel-release', source_plan_digest=SOURCE_DIGEST,
                    smoke_plan_digest=SMOKE_DIGEST, panel_commitment_sha256=digest_object(panel),
                    holdout_protocol_sha256=pin, max_active_seconds=10)
    return approval, panel, protocol


class TestAdaptiveFormalGate(unittest.TestCase):
    def test_passes_digests_not_panel_metadata(self):
        approval, panel, protocol = fixture()
        x = validate_approval(approval, panel, protocol_bytes=protocol)
        self.assertEqual(x['authorization_sha256'], digest_object(approval))
        self.assertEqual(x['panel_commitment_sha256'], digest_object(panel))
        self.assertNotIn('snapshot_url', x)
        self.assertNotIn('custodian_id', x)
        self.assertNotIn('authority_ref', x)

    def test_embargo_rights_and_class_counts_are_not_optional(self):
        approval, panel, protocol = fixture()
        for delta in ({'raw_text_path': 'should_never_pass'}, {'independence_and_rights_verified': False},
                      {'sample_counts': {'0': 4000, '1': 3999}}, {'release_policy': 'release-on-submit'},
                      {'snapshot_url': 'https://someone:secret@example.invalid'},
                      {'snapshot_url': 'https://example.invalid/?signed=redirect'}):
            with self.subTest(delta=delta):
                p = dict(deepcopy(panel), **delta)
                a = dict(approval, panel_commitment_sha256=digest_object(p))
                with self.assertRaises(ValueError):
                    validate_approval(a, p, protocol_bytes=protocol)

    def test_approval_is_narrow_and_pinned(self):
        approval, panel, protocol = fixture()
        for delta in ({'scope': 'train-and-evaluate'}, {'source_plan_digest': 'f'*64},
                      {'smoke_plan_digest': 'f'*64}, {'panel_commitment_sha256': 'f'*64},
                      {'max_active_seconds': True}, {'max_active_seconds': float('inf')},
                      {'max_active_seconds': -1}):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                validate_approval(dict(approval, **delta), panel, protocol_bytes=protocol)
        with self.assertRaises(ValueError):
            validate_approval(approval, panel, protocol_bytes=protocol + b'changed')
