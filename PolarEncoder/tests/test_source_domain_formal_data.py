import csv
import hashlib
import io
import tarfile
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch

from polarenc import data, source_domain_formal_data as formal


_QUOTAS = {'train': 4, 'valid': 2, 'calibration': 2}
_OTHER_MEMBER = 'amazon_review_polarity_csv/test.csv'  # generated undecodable sentinel, never a real split


def _rank(domain, row_id):
    return hashlib.sha256(f'PE8-formal-v1:{domain}:{row_id}'.encode('utf-8')).digest(), row_id


def _oracle(domain, queues, quotas, rank=_rank):
    """Greedy full sort, no prefix/heap or implementation rank helper."""
    seen = set()
    blocks = {}
    for name, quota in quotas.items():
        counts, chosen = [0, 0], []
        for row in sorted(queues[name], key=lambda row: rank(domain, row.id)):
            if counts[row.label] == quota or not row.tokens or row.tokens in seen:
                continue
            seen.add(row.tokens)
            counts[row.label] += 1
            chosen.append(row)
        assert counts == [quota, quota], counts
        blocks[name] = sorted(chosen, key=lambda row: row.id)
    return blocks


def _csv(records):
    stream = io.StringIO(newline='')
    csv.writer(stream, quoting=csv.QUOTE_ALL).writerows(records)
    return stream.getvalue()


def _archive(path, members):
    with tarfile.open(path, 'w:gz') as archive:
        for name, content in members:
            member = tarfile.TarInfo(name)
            if content is None:
                member.type = tarfile.SYMTYPE
                member.linkname = _OTHER_MEMBER
                archive.addfile(member)
            else:
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _fp(entry):
    entry['fingerprint'] = _sha(data._json_bytes(entry['metadata']))


def _resign_encoded(entry, name):
    entry['metadata']['splits'][name]['encoded_sha256'] = formal._encoded_digest(DataSplit(**entry['splits'][name]))
    _fp(entry)


DataSplit = data.DataSplit


class FormalSourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        sst_rows = [(f'SstOnly Shared {label} row{i}', label) for i in range(120) for label in (0, 1)]
        sst_rows += [('ＳＳＴONLY shared 0 row3', 1), ('sstonly shared 1 row2', 1), ('\u2003', 0)]
        content = ('sentence\tlabel\n' + ''.join(f'{text}\t{label}\n' for text, label in sst_rows)).encode()
        self.sst_path = self.dir / 'train.tsv'
        self.sst_path.write_bytes(content)
        self.sst_rows, sst_sha = data._read_source(self.sst_path, fixture=True)
        self.sst_formal, self.sst_eligible = formal._sst2_pools(
            self.sst_rows, pilot_size=64, calibration_size=24, stopped=formal._never_stop)
        self.sst = formal._select_sst2(self.sst_eligible, _QUOTAS, formal._never_stop)
        sst_counts = tuple(sum(y == label for _, y in sst_rows) for label in (0, 1))
        self.sst_identity = formal._sst2_identity(sst_sha, sst_counts)
        self.sst_source = {
            **self.sst_identity,
            'formal_pool_ids_sha256': {k: _sha(data._json_bytes([r.id for r in v])) for k, v in self.sst_formal.items()},
            'eligible_pool_ids_sha256': {k: _sha(data._json_bytes([r.id for r in v])) for k, v in self.sst_eligible.items()},
        }
        per_label = 48
        records = []
        cross = ' '.join(self.sst['train'][0].tokens)
        for label in (0, 1):
            offset = len(records)
            ids = sorted(range(per_label), key=lambda i: _rank('amazon', offset + i))
            bodies = [f'AmazonOnly y{label} row{i}' for i in range(per_label)]
            forced = ['\u2003', cross, r'ＡmazonOnly quoted\nreview "café"', 'amazononly QUOTED\nreview "café"']
            for i, body in zip(ids, forced, strict=False):
                bodies[i] = body
            records.extend((str(label + 1), f'forbiddentitle{i}', body) for i, body in enumerate(bodies))
        self.amazon_rows = [data._Row(i, data.normalize(body.replace(r'\n', ' ')), int(label) - 1)
                            for i, (label, _, body) in enumerate(records)]
        self.amazon_path = self.dir / 'amazon_review_polarity_csv.tgz'
        self.csv = _csv(records).encode()
        _archive(self.amazon_path, [(_OTHER_MEMBER, b'not UTF-8: \xff'), ('wrong/train.csv', b'\xf0'),
                                    (formal.AMAZON_TRAIN_MEMBER, self.csv), ('extra', b'not UTF-8 either: \xfe')])
        self.amazon_identity = self.archive_identity(per_label)
        self.identities = {'sst2': self.sst_identity, 'amazon': self.amazon_identity}

    def archive_identity(self, release_per_label):
        content = self.amazon_path.read_bytes()
        return formal._amazon_identity(_sha(content), len(content), release_per_label)

    def bundles(self):
        amazon = formal._amazon_source(self.amazon_path, quotas=_QUOTAS, identity=self.amazon_identity,
                                       stopped=formal._never_stop)
        return formal._assemble({'sst2': (self.sst, self.sst_source), 'amazon': amazon}, _QUOTAS, formal._never_stop)

    def snapshot(self, sources):
        return formal._snapshot(sources, _QUOTAS, self.identities)

    def restore(self, payload):
        return formal._restore(payload, _QUOTAS, self.identities)

    def test_pinned_formal_defaults_and_early_stop(self):
        self.assertEqual(formal.VERSION, 'PE8-formal-v1')
        self.assertEqual(formal._PER_LABEL, {'train': 20_000, 'valid': 2_000, 'calibration': 384})
        self.assertEqual(formal._protocol(formal._PER_LABEL)['amazon_retained_distinct_per_label'], 44_768)
        self.assertEqual(formal._rank('sst2', 2), int.from_bytes(_rank('sst2', 2)[0], 'big'))
        self.assertNotEqual(formal._rank('sst2', 2), formal._rank('amazon', 2))
        self.assertIsNone(formal.prepare_formal_sources(self.dir / 'missing', self.dir / 'missing', stopped=lambda: True))
        self.assertIsNone(formal.check_sst2_capacity(self.dir / 'missing', stopped=lambda: True))
        with self.assertRaisesRegex(ValueError, 'not training sources'):
            formal.prepare_formal_sources(self.dir / 'test.tsv', self.amazon_path)
        with self.assertRaisesRegex(ValueError, 'original GLUE SST-2 training rows'):
            formal.check_sst2_capacity(self.sst_path)
        with self.assertRaisesRegex(ValueError, 'cache version'):
            formal.thaw_formal_sources({'version': 'PE8-pilot-v1'})

    def test_sampling_matches_full_sort_old_groups_and_joint_vocab(self):
        old = data.prepare_fixture(self.sst_path, stage='formal', pilot_size=64, calibration_size=24)
        old_ids = {name: getattr(old, name).ids.tolist() for name in _QUOTAS}
        self.assertEqual({k: [r.id for r in v] for k, v in self.sst_formal.items()}, old_ids)
        self.assertEqual(set(r.id for r in self.sst_eligible['train']), set(old_ids['train']) - set(old_ids['calibration']))
        expected = {'sst2': _oracle('sst2', self.sst_eligible, _QUOTAS),
                    'amazon': _oracle('amazon', dict.fromkeys(_QUOTAS, self.amazon_rows), _QUOTAS)}
        bundles = self.bundles()
        vocab = data.build_vocab(row.tokens for splits in expected.values() for row in splits['train'])
        self.assertIs(bundles['sst2'].vocab, bundles['amazon'].vocab)
        self.assertIn('sstonly', vocab)
        self.assertIn('amazononly', vocab)
        self.assertFalse(any(word.startswith('forbiddentitle') for word in vocab))
        for domain, bundle in bundles.items():
            self.assertEqual(bundle.vocab, vocab)
            self.assertEqual(bundle.metadata['stage'], 'formal')
            self.assertFalse(bundle.metadata['protocol']['independent_of_pe8_pilot'])
            self.assertFalse(bundle.metadata['protocol']['length_matching'])
            self.assertEqual(bundle.fingerprint, _sha(data._json_bytes(bundle.metadata)))
            seen = set()
            for name, quota in _QUOTAS.items():
                split, rows = getattr(bundle, name), expected[domain][name]
                stats = bundle.metadata['splits'][name]
                self.assertEqual(split.ids.tolist(), [r.id for r in rows])
                self.assertEqual(split.labels.tolist(), [r.label for r in rows])
                self.assertEqual(stats['label_counts'], {'0': quota, '1': quota})
                self.assertEqual(stats['normalized_sha256'], _sha(data._json_bytes([[r.id, r.label, r.tokens] for r in rows])))
                for pos, row in enumerate(rows):
                    self.assertTrue(row.tokens)
                    self.assertNotIn(row.tokens, seen)
                    seen.add(row.tokens)
                    self.assertEqual((split.tokens[pos].tolist(), split.mask[pos].tolist()), data.encode_tokens(row.tokens, vocab))
        tables = [bundle.metadata['cross_domain_overlap_sst2_by_amazon'] for bundle in bundles.values()]
        full_overlap = {s: {a: len({r.tokens for r in expected['sst2'][s]} & {r.tokens for r in expected['amazon'][a]})
                            for a in _QUOTAS} for s in _QUOTAS}
        self.assertEqual(tables, [full_overlap, full_overlap])
        self.assertEqual(full_overlap['train']['train'], 1)

    def test_capacity_checks_greedy_failure_even_if_each_label_unique_count_suffices(self):
        valid = formal._sst2_capacity(self.sst_eligible, _QUOTAS, formal._never_stop)
        self.assertTrue(valid['feasible'])
        self.assertIsNone(valid['shortfall'])
        quota = dict.fromkeys(_QUOTAS, 1)
        a, b, c = sorted(range(2, 5), key=lambda i: _rank('sst2', i))
        # A feasible allocation could assign the common text to 0 and spare to 1,
        # but the fixed rank assigns the common text to 1 first, exhausting 0.
        rows = [data._Row(a, ('same',), 1), data._Row(b, ('same',), 0), data._Row(c, ('spare',), 1)]
        report = formal._sst2_capacity(dict.fromkeys(quota, rows), quota, formal._never_stop)
        self.assertEqual(report['pools']['train'], {'nonempty_unique_by_label': {'0': 1, '1': 2},
                                                   'cross_label_overlap': 1, 'nonempty_unique': 2})
        self.assertFalse(report['feasible'])
        self.assertIn('sst2 train: insufficient distinct nonempty label 0', report['shortfall'])

    def test_amazon_2k_bound_one_pass_with_all_opposite_conflicts(self):
        quotas = {'train': 2, 'valid': 1, 'calibration': 1}
        common = ['one', 'two', 'three', 'four']
        negative = [*common[:2], 'own one', 'own two', common[2], 'own three', common[3], 'own four',
                    'unused', 'UNUSED']
        positive = [*common, 'five', 'six', 'seven', 'eight', 'nine', 'ten']
        records = [(str(label + 1), 'unused title', body) for label, bodies in enumerate((negative, positive))
                   for body in bodies]
        order = {i: place for place, i in enumerate([*range(10, 14), *range(0, 10), *range(14, 20)])}
        rows = [data._Row(i, data.normalize(body), int(label) - 1) for i, (label, _, body) in enumerate(records)]
        expected = _oracle('amazon', dict.fromkeys(quotas, rows), quotas, rank=lambda _, i: (order[i], i))

        class OnePass(io.StringIO):
            def seek(self, *args, **kwargs):
                raise AssertionError('Amazon CSV was rewound')

        calls = []

        def rank(domain, row_id):
            self.assertEqual(domain, 'amazon')
            calls.append(row_id)
            return order[row_id]

        actual = formal._amazon_records(OnePass(_csv(records)), quotas=quotas, release_per_label=10,
                                        stopped=formal._never_stop, rank=rank)
        self.assertEqual(actual, expected)
        self.assertEqual(calls, list(range(20)))
        self.assertEqual([r.id for r in actual['calibration']], [7, 13])

    def test_full_text_dedup_is_not_encoded_prefix_dedup(self):
        long = 'word ' * data.MAX_LEN
        records = [('1', 'ignored', long + tail) for tail in ('one', 'two', 'three', 'three')]
        records += [('2', 'ignored', f'other{i}') for i in range(4)]
        quotas = dict.fromkeys(_QUOTAS, 1)
        selected = formal._amazon_records(io.StringIO(_csv(records)), quotas=quotas, release_per_label=4,
                                          stopped=formal._never_stop, rank=lambda _, i: i)
        self.assertEqual([selected[k][0].id for k in quotas], [0, 1, 2])
        vocab = data.build_vocab(row.tokens for row in selected['train'])
        self.assertEqual(data.encode_tokens(selected['train'][0].tokens, vocab),
                         data.encode_tokens(selected['valid'][0].tokens, vocab))

    def test_archive_pins_regular_unique_train_member_and_strict_labels(self):
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            formal._amazon_source(self.amazon_path, quotas=_QUOTAS,
                                  identity={**self.amazon_identity, 'raw_sha256': '0' * 64}, stopped=formal._never_stop)
        with self.assertRaisesRegex(ValueError, 'Expected the original'):
            formal._amazon_source(self.dir / 'test.csv', quotas=_QUOTAS, identity=self.amazon_identity,
                                  stopped=formal._never_stop)
        for members, message in (
            ([], 'missing train member'),
            ([(formal.AMAZON_TRAIN_MEMBER, None)], 'unique regular member'),
            ([(formal.AMAZON_TRAIN_MEMBER, self.csv)] * 2, 'unique regular member'),
        ):
            with self.subTest(message=message, members=len(members)):
                _archive(self.amazon_path, [(_OTHER_MEMBER, b'\xff'), *members])
                with self.assertRaisesRegex(ValueError, message):
                    formal._amazon_source(self.amazon_path, quotas=_QUOTAS, identity=self.archive_identity(48),
                                          stopped=formal._never_stop)
        with self.assertRaisesRegex(ValueError, 'Malformed Amazon train CSV record 1'):
            formal._amazon_records(io.StringIO('"1","title","body"\n"3","title","body"\n'), quotas=_QUOTAS,
                                   release_per_label=1, stopped=formal._never_stop)
        with self.assertRaisesRegex(ValueError, 'label counts differ'):
            formal._amazon_records(io.StringIO('"1","title","body"\n'), quotas=_QUOTAS,
                                   release_per_label=1, stopped=formal._never_stop)
        stop = iter((False, True))
        self.assertIsNone(formal._amazon_records(io.StringIO('"1","title","body"\nmalformed'), quotas=_QUOTAS,
                                                 release_per_label=1, stopped=lambda: next(stop)))

    def test_cache_round_trip_and_tamper_checks(self):
        bundles = self.bundles()
        payload = self.snapshot(bundles)
        self.assertNotEqual(bundles['sst2'].train.tokens.data_ptr(), payload['domains']['sst2']['splits']['train']['tokens'].data_ptr())
        self.assertIsNot(bundles['sst2'].metadata, payload['domains']['sst2']['metadata'])
        with io.BytesIO() as stream:
            torch.save(payload, stream)
            stream.seek(0)
            loaded = torch.load(stream, map_location='cpu', weights_only=True)
        # Only synthetic raw files are deleted. Thaw does not consult them.
        self.sst_path.unlink()
        self.amazon_path.unlink()
        restored = self.restore(loaded)
        self.assertIs(restored['sst2'].vocab, restored['amazon'].vocab)
        for domain in bundles:
            actual, expected = restored[domain], bundles[domain]
            self.assertEqual(actual.fingerprint, expected.fingerprint)
            self.assertEqual(actual.vocab, expected.vocab)
            self.assertEqual(actual.metadata, expected.metadata)
            for name in _QUOTAS:
                for field in formal._FIELDS:
                    self.assertTrue(getattr(getattr(actual, name), field).equal(getattr(getattr(expected, name), field)))
        bad = deepcopy(payload)
        bad['domains']['amazon']['splits']['valid']['tokens'][0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'encoded digest'):
            self.restore(bad)
        bad = deepcopy(payload)
        entry = bad['domains']['amazon']
        entry['splits']['valid']['tokens'][0, 0] = len(bad['vocab'])
        _resign_encoded(entry, 'valid')
        with self.assertRaisesRegex(ValueError, 'token IDs or padding mask'):
            self.restore(bad)
        bad = deepcopy(payload)
        entry = bad['domains']['amazon']
        entry['splits']['valid']['mask'][0, 0] = False
        _resign_encoded(entry, 'valid')
        with self.assertRaisesRegex(ValueError, 'token IDs or padding mask'):
            self.restore(bad)
        bad = deepcopy(payload)
        entry = bad['domains']['amazon']
        entry['metadata']['source']['member'] = _OTHER_MEMBER
        _fp(entry)
        with self.assertRaisesRegex(ValueError, 'source provenance'):
            self.restore(bad)
        bad = deepcopy(payload)
        entry = bad['domains']['sst2']
        entry['metadata']['splits']['train']['conflict_rows'] = False
        _fp(entry)
        with self.assertRaisesRegex(ValueError, 'split statistics'):
            self.restore(bad)
        bad = deepcopy(payload)
        entry = bad['domains']['sst2']
        entry['metadata']['cross_domain_overlap_sst2_by_amazon']['train']['train'] = 0
        _fp(entry)
        with self.assertRaisesRegex(ValueError, 'disagree on cross-domain overlap'):
            self.restore(bad)
        with self.assertRaisesRegex(ValueError, 'sharing one vocabulary'):
            formal.freeze_formal_sources({'sst2': bundles['sst2']})
