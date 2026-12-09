"""PE9 custody checks using only self-generated fixtures (no network, corpus or model imports)."""
import ast
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from polarenc import pe9_ed_commitment as ed


HEADER = b'conv_id,utterance_idx,context,prompt,ignored1,ignored2,ignored3,ignored4'
SECRET = 'synthetic-do-not-print'


def row(key, turn=1, emotion='sad', prompt='synthetic_comma_ prompt', width=8):
    return (','.join([key, str(turn), emotion, prompt] + ['unused'] * (width - 4)) + '\r\n').encode('utf-8')


def member(*rows, width=8):
    header = HEADER + (b',ignored5' if width == 9 else b'') + b'\r\n'
    return header + b''.join(rows)


def tar_fixture(path, members, *, extra=()):
    with tarfile.open(path, 'w:gz') as archive:
        for name, data in (*members, *extra):
            info = tarfile.TarInfo(name)
            if data is None:
                info.type = tarfile.SYMTYPE
                info.linkname = SECRET
                archive.addfile(info)
            else:
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))


def members_from(train, valid=None, test=None):
    return [('./empatheticdialogues/train.csv', train),
            ('empatheticdialogues/valid.csv', valid if valid is not None else member(row('v0'))),
            ('empatheticdialogues/test.csv', test if test is not None else member(row('t0', emotion='joyful')))]


def digest(data):
    return hashlib.sha256(data).hexdigest()


class TestEDCommitment(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.archive = self.root / 'input.tar.gz'

    def test_full_gate_shape_hashes_and_metadata_only_handoff(self):
        candidates = {0: [f'train:盲-neg-{i}' for i in range(4002)] + ['valid:v0'],
                      1: [f'train:盲-pos-{i}' for i in range(4003)] + ['test:t0']}
        train = member(
            *(row(key.split(':', 1)[1], emotion=emotion, prompt=SECRET)
              for label, emotion in ((0, 'sad'), (1, 'joyful')) for key in candidates[label][:-1]),
            row('盲-neg-0', turn=2, prompt=SECRET, width=9), row('filtered', emotion='surprised'),
            row('blank', prompt='   '), row('both', emotion='surprised', prompt='\t'), width=9,
        )
        sources = members_from(train)
        tar_fixture(self.archive, sources, extra=(('never-opened', b'\xff'),))
        output = self.root / 'custody'
        downloaded = []

        def fake_download(endpoint, path):
            downloaded.append(path)
            self.assertFalse(path.is_relative_to(ed.REPOSITORY))
            shutil.copyfile(self.archive, path)
            return endpoint

        with patch.object(ed, '_download', side_effect=fake_download), patch.object(ed, 'OUTPUT', output):
            panel = ed.commit(endpoint=ed.ENDPOINTS['mirror'], custodian_id='synthetic-test',
                              approval_ref='goal-synthetic/revision-1', decision_ref='synthetic-choice', reviewed=True)
            with self.assertRaisesRegex(ed.CustodyError, 'output-already-exists'):
                ed.commit(endpoint=ed.ENDPOINTS['mirror'], custodian_id='synthetic-test',
                          approval_ref='goal-synthetic/revision-1', decision_ref='synthetic-choice', reviewed=True)
        self.assertEqual(len(downloaded), 1)
        self.assertFalse(downloaded[0].parent.exists())
        gate = ast.parse(Path(ed.__file__).with_name('adaptive_formal_gate.py').read_bytes())
        actual_fields = next(ast.literal_eval(node.value) for node in gate.body if isinstance(node, ast.Assign)
                             and any(isinstance(t, ast.Name) and t.id == 'PANEL_FIELDS' for t in node.targets))
        self.assertEqual(set(panel), actual_fields)
        self.assertEqual(panel['sample_counts'], {'0': 4000, '1': 4000})
        self.assertEqual(panel['eligible_counts'], {'0': 4003, '1': 4004})
        self.assertEqual(json.loads((output / 'commitment.json').read_bytes()), panel)
        expected = []
        for label, keys in candidates.items():
            ranks = sorted(keys, key=lambda key: (digest(('PE9-ed-v1:' + key).encode('utf-8')), key.encode('utf-8')))
            expected.extend([key, label] for key in ranks[:4000])
        expected.sort(key=lambda pair: pair[0].encode('utf-8'))
        self.assertEqual(panel['sample_id_label_sha256'],
                         digest(json.dumps(expected, ensure_ascii=False, separators=(',', ':')).encode('utf-8')))
        for name in ('permissions', 'eligibility', 'embargo'):
            raw = (output / f'{name}_evidence.json').read_bytes()
            self.assertEqual(digest(raw), panel[f'{name}_evidence_sha256'])
        eligibility = json.loads((output / 'eligibility_evidence.json').read_bytes())
        self.assertEqual(eligibility['member_sha256_by_split'],
                         {split: digest(data) for split, (_, data) in zip(ed.SPLITS, sources, strict=True)})
        self.assertEqual(eligibility['schema_by_split']['train']['header_field_count'], 9)
        self.assertEqual(eligibility['schema_by_split']['train']['row_counts_by_field_count']['9'], 1)
        self.assertEqual(eligibility['aggregate_by_split']['train']['blank_prompt'], 2)
        self.assertEqual(eligibility['aggregate_by_split']['train']['outside_mapping'], 2)
        self.assertEqual(eligibility['aggregate_by_split']['train']['blank_prompt_and_outside_mapping'], 1)
        self.assertEqual(len(list(output.iterdir())), 4)
        for path in output.iterdir():
            raw = path.read_bytes()
            for marker in (SECRET, '盲-neg-0', 'synthetic_comma_', 'surprised', 'unused'):
                self.assertNotIn(marker.encode('utf-8'), raw)

    def test_strict_non_sensitive_failures(self):
        malformed = (
            ('invalid-conversation-id', member(row(SECRET + '\t'))),
            ('invalid-turn-index', member(row('id', turn=SECRET))),
            ('duplicate-turn-index', member(row(SECRET), row(SECRET, turn='01'))),
            ('inconsistent-context-or-prompt', member(row('id'), row('id', turn=2, prompt=SECRET))),
            ('inconsistent-context-or-prompt', member(row('id'), row('id', turn=2, emotion='joyful'))),
            ('unrecognized-published-emotion', member(row('id', emotion=SECRET))),
            ('record-field-count-not-8-or-9', member(row('id', width=7))),
            ('invalid-member-utf8', member(b'id,1,sad,\xff,ignore,ignore,ignore,ignore\n')),
            ('header-first-four-fields-mismatch', member(row('id')).replace(b'conv_id,', b'wrong,')),
            ('header-field-count-not-8-or-9', member(row('id')).replace(b',ignored4', b'')),
        )
        for reason, train in malformed:
            with self.subTest(reason=reason):
                tar_fixture(self.archive, members_from(train))
                with self.assertRaises(ed.CustodyError) as failure:
                    ed._inspect(self.archive)
                self.assertEqual(str(failure.exception), reason)
                self.assertNotIn(SECRET, str(failure.exception))
        tar_fixture(self.archive, members_from(member(row(SECRET)), member(row(SECRET))))
        with self.assertRaisesRegex(ed.CustodyError, 'id-in-multiple-splits'):
            ed._inspect(self.archive)
        tar_fixture(self.archive, members_from(member(row(SECRET))))
        with self.assertRaises(ed.CustodyError) as failure:
            ed._inspect(self.archive)
        self.assertEqual(failure.exception.counts, {'0': 2, '1': 1})

    def test_tar_members_fail_before_any_extraction(self):
        train = member(row('id'))
        exact = 'empatheticdialogues/train.csv'
        for reason, sources in (('duplicate-required-tar-member', members_from(train) + [(exact, train)]),
                                ('missing-required-tar-member', members_from(train)[1:] + [('././' + exact, train)]),
                                ('not-regular-nonsparse', [(exact, None)] + members_from(train)[1:])):
            with self.subTest(reason=reason):
                tar_fixture(self.archive, sources)
                with patch('tarfile.TarFile.extractfile') as extraction:
                    with self.assertRaisesRegex(ed.CustodyError, reason):
                        ed._inspect(self.archive)
                extraction.assert_not_called()

    def test_unpinned_transfer_fails_and_unapproved_redirect_cannot_be_followed(self):
        with self.assertRaisesRegex(ed.CustodyError, 'redirect-not-to-approved'):
            ed.OfficialRedirectOnly().redirect_request(None, None, 302, '', {}, 'https://example.invalid/payload')
        fake = io.BytesIO(b'wrong archive')
        fake.geturl = lambda: ed.ENDPOINTS['mirror']
        fake.status = 200
        with patch.object(ed, 'build_opener') as opener:
            opener.return_value.open.return_value = fake
            with self.assertRaisesRegex(ed.CustodyError, 'archive-sha256-mismatch'):
                ed._download(ed.ENDPOINTS['mirror'], self.archive)
            opener.return_value.open.assert_called_once()

    def test_failed_custody_removes_archive_and_redacts_unexpected_parser_errors(self):
        downloaded = []

        def fake_download(endpoint, path):
            downloaded.append(path)
            path.write_text(SECRET, encoding='utf-8')
            return endpoint

        out, err = io.StringIO(), io.StringIO()
        with (patch.object(ed, '_download', side_effect=fake_download),
              patch.object(ed, '_inspect', side_effect=RuntimeError(SECRET)),
              patch.object(ed, 'OUTPUT', self.root / 'no-output'), redirect_stdout(out), redirect_stderr(err)):
            code = ed.main(['--custodian-id', 'synthetic', '--approval-ref', 'synthetic-goal',
                            '--decision-ref', 'synthetic-review', '--attest-reviewed'])
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue(), '')
        self.assertNotIn(SECRET, err.getvalue())
        self.assertEqual(json.loads(err.getvalue()), {'status': 'stopped', 'temporary_archive_removed': True,
                                                     'reason': 'unexpected-acquisition-or-custody-failure'})
        self.assertFalse(downloaded[0].parent.exists())
        self.assertFalse((self.root / 'no-output').exists())

    def test_attestation_is_required_before_network_access(self):
        with patch.object(ed, '_download') as download:
            with self.assertRaisesRegex(ed.CustodyError, 'reviewed-independent-authorization-reference-required'):
                ed.commit(endpoint=ed.ENDPOINTS['primary'], custodian_id='synthetic', approval_ref='synthetic-goal',
                          decision_ref='synthetic-choice', reviewed=False)
        download.assert_not_called()


if __name__ == '__main__':
    unittest.main()
