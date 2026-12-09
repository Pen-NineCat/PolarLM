"""ScandiSent custody tests: synthetic archives, mock HTTP, no other data or models."""
import ast
from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings
from zipfile import ZipFile, ZipInfo

from polarenc import pe8_scandisent_commitment as custody


SECRET = 'synthetic-private-review-样本'
HEADER = ('text', 'label')
PROTOCOL = b'Synthetic custody protocol (no real data access).\n'
REVIEW = b'Synthetic reviewed evidence (no real source or decision).\n'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def member_csv(rows, header=HEADER, encoding='utf-8'):
    output = io.StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue().encode(encoding)


def archive_zip(raw, *, member=custody.MEMBER, duplicate=False):
    buffer = io.BytesIO()
    with ZipFile(buffer, 'w') as archive:
        archive.writestr('unselected/never-open.txt', b'\xff\x00\xff')
        archive.writestr(member, raw)
        if duplicate:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                archive.writestr(member, raw)
    return buffer.getvalue()


class FakeResponse(io.BytesIO):
    status = 200

    def geturl(self):
        return custody.ENDPOINTS['author']


class TestScandiSentCommitment(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project = self.root / 'project'
        docs = self.project / 'Docs'
        docs.mkdir(parents=True)
        (docs / 'protocol.md').write_bytes(PROTOCOL)
        (docs / 'review.md').write_bytes(REVIEW)
        self.output = self.project / 'results' / 'custody'
        self.archive = self.root / 'synthetic.zip'
        self.review = custody._Reviewed('Docs/protocol.md', digest(PROTOCOL), 'Docs/review.md', digest(REVIEW),
                                         'a' * 64, HEADER, 'utf-8', 'synthetic-custody-approval',
                                         'synthetic-rights-and-embargo-review')

    def pins(self, archive, csv_bytes):
        git_bytes = f'blob {len(archive)}\0'.encode('ascii') + archive
        return patch.multiple(custody, PROJECT=self.project, OUTPUT=self.output, ARCHIVE_SIZE=len(archive),
                              ARCHIVE_SHA256=digest(archive), ARCHIVE_GIT_BLOB_SHA1=hashlib.sha1(git_bytes).hexdigest(),
                              MEMBER_SIZE=len(csv_bytes), REVIEWED=replace(self.review, member_sha256=digest(csv_bytes)))

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            result = custody.main(list(args))
        return result, out.getvalue(), err.getvalue()

    def test_full_zip_pipeline_and_metadata_handoff(self):
        rows = [(SECRET, str(i % 2)) for i in range(10_000)]
        rows[1] = ('\u2003\t', '1')
        rows[14] = ('', '0')
        rows[18] = (SECRET + ', "quoted"\r\nmultiline entry', '0')
        csv_bytes = member_csv(rows)
        zip_bytes = archive_zip(csv_bytes)
        downloaded = []
        download = custody._download

        def record_download(endpoint, path):
            downloaded.append(path)
            self.assertFalse(path.is_relative_to(custody.REPOSITORY.resolve()))
            return download(endpoint, path)

        args = ('--endpoint', 'author', '--custodian-id', 'synthetic', '--attest-custody-only')
        with (self.pins(zip_bytes, csv_bytes), patch.object(custody, 'build_opener') as build,
              patch.object(custody, '_download', side_effect=record_download)):
            build.return_value.open.return_value = FakeResponse(zip_bytes)
            code, out, err = self.run_cli(*args)
            second_code, second_out, second_err = self.run_cli(*args)
            build.return_value.open.assert_called_once_with(custody.ENDPOINTS['author'], timeout=60)
        self.assertEqual((code, err), (0, ''))
        self.assertEqual((second_code, second_out), (1, ''))
        self.assertEqual(json.loads(second_err)['reason'], 'commitment-output-already-exists')
        self.assertEqual(len(downloaded), 1)
        self.assertFalse(downloaded[0].parent.exists())
        self.assertNotIn(SECRET, out)
        panel = json.loads((self.output / 'commitment.json').read_bytes())
        self.assertEqual(panel['archive_sha256'], digest(zip_bytes))
        self.assertEqual(panel['member_sha256'], digest(csv_bytes))
        self.assertEqual(panel['holdout_protocol_sha256'], digest(PROTOCOL))
        self.assertEqual(panel['selection_code_sha256'], digest(Path(custody.__file__).read_bytes()))
        self.assertEqual(panel['sample_counts'], {'0': 4000, '1': 4000})
        self.assertEqual(panel['eligible_counts'], {'0': 4999, '1': 4999})
        self.assertEqual(panel['scope'], 'metadata-only-embargoed')
        self.assertEqual(panel['release_policy'], 'separate-authorization-after-full-matrix')
        self.assertEqual(json.loads(out)['sample_id_label_sha256'], panel['sample_id_label_sha256'])

        selected = []
        for label in (0, 1):
            eligible = (i for i, (text, value) in enumerate(rows) if text.strip() and str(label) == value)
            rank = sorted(eligible, key=lambda i: (digest(f'PE8-scandisent-en-v1:{i}'.encode('utf-8')), i))
            selected.extend([i, label] for i in rank[:4000])
        selected.sort()
        self.assertEqual(panel['sample_id_label_sha256'], digest(json.dumps(selected, separators=(',', ':')).encode()))

        # Read the field contract without importing training-facing modules.
        gate = ast.parse(Path(custody.__file__).with_name('source_domain_gate.py').read_bytes())
        constants = {node.targets[0].id: node.value for node in gate.body if isinstance(node, ast.Assign)
                     and isinstance(node.targets[0], ast.Name)}
        evidence_names = ast.literal_eval(constants['EVIDENCE'])
        contract = {ast.literal_eval(node) for node in constants['COMMITMENT_FIELDS'].elts
                    if not isinstance(node, ast.Starred)}
        self.assertEqual(set(panel), contract | {f'{name}_evidence_sha256' for name in evidence_names})
        self.assertEqual(panel['kind'], ast.literal_eval(constants['COMMITMENT']))
        self.assertEqual(panel['release_policy'], ast.literal_eval(constants['RELEASE']))
        expected_files = {'commitment.json'}
        for name in evidence_names:
            filename = f'{name}_evidence.json'
            expected_files.add(filename)
            raw = (self.output / filename).read_bytes()
            self.assertEqual(digest(raw), panel[f'{name}_evidence_sha256'])
            self.assertNotIn(SECRET.encode('utf-8'), raw)
        self.assertEqual({file.name for file in self.output.iterdir()}, expected_files)
        eligibility = json.loads((self.output / 'eligibility_evidence.json').read_bytes())
        self.assertEqual(eligibility['aggregate'], {
            'source_rows': 10000, 'published_label_counts': {'0': 5000, '1': 5000}, 'blank_rows': 2,
            'blank_by_published_label': {'0': 1, '1': 1}, 'nonbinary_rows': 0, 'blank_and_nonbinary_rows': 0,
            'eligible_counts': {'0': 4999, '1': 4999},
        })

    def test_review_pin_and_attestation_required_before_download(self):
        with patch.object(custody, '_download') as download, patch.object(custody, 'PROJECT', self.project):
            for review, attested, reason in (
                (None, True, 'frozen-custody-review-not-configured'),
                (self.review, False, 'custody-only-attestation-and-custodian-required'),
                (replace(self.review, protocol_sha256='0' * 64), True, 'frozen-protocol-or-review-pin-mismatch'),
                (replace(self.review, review_sha256='0' * 64), True, 'frozen-protocol-or-review-pin-mismatch'),
                (replace(self.review, member_sha256='not-sha256'), True, 'invalid-frozen-custody-review-configuration'),
            ):
                with self.subTest(reason=reason), patch.object(custody, 'REVIEWED', review):
                    with self.assertRaisesRegex(custody.CustodyError, reason):
                        custody.commit(endpoint=custody.ENDPOINTS['author'], custodian_id='synthetic', attested=attested)
            download.assert_not_called()

    def test_csv_failures_never_echo_input(self):
        bad = (
            ('csv-header-mismatch', member_csv([], header=(SECRET, 'label'))),
            ('invalid-member-encoding', b'text,label\n\xff,0\n'),
            ('malformed-csv-record', member_csv([(SECRET, '0', 'unexpected-field')])),
            ('malformed-csv-record', (f'text,label\n{SECRET}\0,0\n').encode()),
            ('malformed-csv-record', (f'text,label\n"{SECRET}"unexpected,0\n').encode()),
            ('malformed-csv-record', (f'text,label\n"{SECRET},0\n').encode()),
        )
        for reason, raw in bad:
            with self.subTest(reason=reason), self.assertRaises(custody.CustodyError) as raised:
                custody._analyze_member(raw, self.review)
            self.assertEqual(str(raised.exception), reason)
        for args in (('--endpoint', SECRET), ('--' + SECRET,), ('--custodian-id', SECRET, '--attest-custody-only')):
            code, out, err = self.run_cli(*args)
            self.assertEqual((code, out), (1, ''))
            self.assertNotIn(SECRET, err)

    def test_denominators_and_nonbinary_are_aggregate_only(self):
        rows = [(SECRET, '0')] * 5000 + [(SECRET, '1')] * 5000
        for sample, reason, field, count in (
            (rows[:-1], 'published-row-count-mismatch', 'source_rows', 9999),
            ([(' ', SECRET)] + rows[1:], 'published-label-counts-mismatch', 'blank_and_nonbinary_rows', 1),
            ([(SECRET, ' 0')] + rows[1:], 'published-label-counts-mismatch', 'nonbinary_rows', 1),
            ([(SECRET, '1')] + rows[1:], 'published-label-counts-mismatch', 'nonbinary_rows', 0),
            ([(' ', '0')] * 1001 + rows[1001:], 'eligible-class-below-required-size', 'blank_rows', 1001),
        ):
            with self.subTest(reason=reason, field=field), self.assertRaises(custody.CustodyError) as raised:
                custody._analyze_member(member_csv(sample), self.review)
            self.assertEqual(str(raised.exception), reason)
            self.assertEqual(raised.exception.counts[field], count)
            self.assertNotIn(SECRET, json.dumps(raised.exception.counts, ensure_ascii=False))

    def test_numeric_tie_breaker(self):
        with patch.object(custody.hashlib, 'sha256') as sha:
            sha.return_value.digest.return_value = b'tie'
            self.assertEqual(sorted([10, 2, 1], key=custody._rank_key), [1, 2, 10])
            self.assertEqual(sha.call_args_list[0].args, (b'PE8-scandisent-en-v1:10',))

    def test_exact_zip_member_before_parsing(self):
        raw = member_csv([])
        link = ZipInfo(custody.MEMBER)
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for reason, archive, size, sha in (
            ('required-member-missing-or-duplicate', archive_zip(raw, member='./' + custody.MEMBER), len(raw), digest(raw)),
            ('required-member-missing-or-duplicate', archive_zip(raw, duplicate=True), len(raw), digest(raw)),
            ('required-member-not-unencrypted-regular-file', archive_zip(raw, member=link), len(raw), digest(raw)),
            ('member-size-mismatch', archive_zip(raw), len(raw) + 1, digest(raw)),
            ('member-sha256-mismatch', archive_zip(raw), len(raw), '0' * 64),
        ):
            self.archive.write_bytes(archive)
            with (self.subTest(reason=reason), patch.object(custody, 'MEMBER_SIZE', size),
                  self.assertRaisesRegex(custody.CustodyError, reason)):
                custody._read_pinned_member(self.archive, sha)

    def test_unapproved_endpoint_and_transfer_bounds(self):
        with patch.object(custody, 'build_opener') as build:
            with self.assertRaisesRegex(custody.CustodyError, 'unapproved-download-endpoint'):
                custody._download('https://invalid.example/file', self.archive)
            build.assert_not_called()
            with self.assertRaisesRegex(custody.CustodyError, 'redirect-not-to-approved'):
                custody._ApprovedRedirectOnly().redirect_request(None, None, 302, '', {}, 'https://invalid.example/file')
            for data in (b'short', b'x' * 13):
                with self.subTest(size=len(data)), patch.object(custody, 'ARCHIVE_SIZE', 12):
                    build.return_value.open.return_value = FakeResponse(data)
                    with self.assertRaisesRegex(custody.CustodyError, 'archive-size-mismatch'):
                        custody._download(custody.ENDPOINTS['author'], self.archive)
                    self.archive.unlink()

    def test_archive_checks_before_member_access_and_cleanup(self):
        raw = member_csv([])
        archive = archive_zip(raw)
        paths = []

        def download(endpoint, path):
            paths.append(path)
            path.write_bytes(archive)
            return endpoint

        with (self.pins(archive, raw), patch.object(custody, '_download', side_effect=download),
              patch.object(custody, 'ZipFile') as open_zip):
            for pin, reason in (('ARCHIVE_SHA256', 'archive-sha256-mismatch'),
                                ('ARCHIVE_GIT_BLOB_SHA1', 'archive-git-blob-sha1-mismatch')):
                with self.subTest(reason=reason), patch.object(custody, pin, '0' * 64):
                    code, out, err = self.run_cli('--custodian-id', 'synthetic', '--attest-custody-only')
                    self.assertEqual((code, out), (1, ''))
                    self.assertEqual(json.loads(err), {'status': 'stopped', 'reason': reason,
                                                      'temporary_archive_removed': True})
            open_zip.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertEqual(len(paths), 2)
        self.assertTrue(all(not path.parent.exists() for path in paths))

    def test_parse_failure_cleans_up_and_unexpected_details_are_redacted(self):
        raw = member_csv([(SECRET, '0')])
        archive = archive_zip(raw)
        paths = []

        def download(endpoint, path):
            paths.append(path)
            path.write_bytes(archive)
            return endpoint

        with (self.pins(archive, raw), patch.object(custody, '_download', side_effect=download),
              patch.object(custody, '_analyze_member', side_effect=RuntimeError(SECRET))):
            code, out, err = self.run_cli('--custodian-id', 'synthetic', '--attest-custody-only')
        self.assertEqual((code, out), (1, ''))
        self.assertNotIn(SECRET, err)
        self.assertEqual(json.loads(err), {'status': 'stopped', 'reason': 'unexpected-acquisition-or-custody-failure',
                                          'temporary_archive_removed': True})
        self.assertFalse(paths[0].parent.exists())
        self.assertFalse(self.output.exists())

    def test_repository_temp_directory_is_rejected_before_download(self):
        with (patch.object(custody, 'gettempdir', return_value=str(custody.REPOSITORY)),
              patch.object(custody, 'TemporaryDirectory') as temporary, patch.object(custody, '_download') as download):
            with self.assertRaisesRegex(custody.CustodyError, 'system-temp-is-inside-repository'):
                custody._acquire(custody.ENDPOINTS['author'], self.review)
            temporary.assert_not_called()
            download.assert_not_called()


if __name__ == '__main__':
    unittest.main()
