import csv
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from polarenc import data, source_domain_data as pe8


_SPLITS = {'train': 4, 'valid': 2, 'calibration': 2}
_TEST_MEMBER = 'amazon_review_polarity_csv/test.csv'


def _rank(domain, row_id):
    return hashlib.sha256(f'PE8-pilot-v1:{domain}:{row_id}'.encode('utf-8')).digest(), row_id


def _oracle(domain, eligible, quotas):
    """Full sorting and greedy assignment; no cutoff or heap for duplicates."""
    selected = {}
    seen_texts, seen_ids = set(), set()
    for name, quota in quotas.items():
        counts, ids = [0, 0], []
        for row_id, label, tokens in sorted(eligible[name], key=lambda row: _rank(domain, row[0])):
            if row_id in seen_ids or counts[label] == quota or not tokens or tokens in seen_texts:
                continue
            seen_texts.add(tokens)
            seen_ids.add(row_id)
            counts[label] += 1
            ids.append(row_id)
        if counts != [quota, quota]:
            raise AssertionError(f'Test fixture has insufficient {name} rows: {counts}')
        selected[name] = sorted(ids)
    return selected


def _tsv(path, rows):
    path.write_bytes(('sentence\tlabel\n' + ''.join(f'{text}\t{label}\n' for text, label in rows)).encode())
    return path


def _csv(records):
    out = io.StringIO(newline='')
    csv.writer(out, quoting=csv.QUOTE_ALL).writerows(records)
    return out.getvalue()


def _archive(path, members):
    with tarfile.open(path, 'w:gz') as archive:
        for name, contents in members:
            info = tarfile.TarInfo(name)
            if contents is None:
                info.type = tarfile.SYMTYPE
                info.linkname = _TEST_MEMBER
                archive.addfile(info)
            else:
                info.size = len(contents)
                archive.addfile(info, io.BytesIO(contents))
    return path


def _pinned_amazon(path):
    raw = path.read_bytes()
    return {**pe8.AMAZON, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


class SourceDomainDataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.sst2_rows = [(f'SSTcommon SST{label}row{i}', label) for i in range(80) for label in (0, 1)]
        self.sst2_rows.extend([('ＳＳＴcommon sst0row3', 1), ('ＳＳＴcommon sst1row3', 1), ('\u2003', 0)])
        self.sst2_path = _tsv(self.folder / 'train.tsv', self.sst2_rows)
        self.amazon_path = self.folder / 'amazon_review_polarity_csv.tgz'
        # In rank order, empties and duplicates precede useful rows. One raw body
        # uses a literal escaped newline, another uses a physical CSV field newline.
        self.amazon_rows = []
        for label in (0, 1):
            base = len(self.amazon_rows)
            candidates = sorted(range(32), key=lambda i: _rank('amazon', base + i))
            bodies = [f'Amazoncommon Amazon{label}row{i}' for i in range(32)]
            for i, body in zip(candidates, ['\u2003', r'Ａmazon Shared\nText', 'amazon shared\ntext',
                                          f'quoted "review" café contentclass{label}'], strict=False):
                bodies[i] = body
            self.amazon_rows.extend((str(label + 1), f'forbiddentitle{i}', body) for i, body in enumerate(bodies))
        self.train_csv = _csv(self.amazon_rows).encode()
        _archive(self.amazon_path, [(_TEST_MEMBER, b'not CSV and not UTF-8: \xff'),
                                    ('other/train.csv', b'wrong path \xfe'),
                                    (pe8.AMAZON_TRAIN_MEMBER, self.train_csv),
                                    ('unexpected/extra', b'\xff\xfe')])
        settings = ExitStack()
        self.addCleanup(settings.close)
        sha = hashlib.sha256(self.sst2_path.read_bytes()).hexdigest()
        sst_counts = tuple(sum(y == label for _, y in self.sst2_rows) for label in (0, 1))
        settings.enter_context(patch.multiple(data, OFFICIAL_TRAIN_SHA256=sha,
                                              OFFICIAL_TRAIN_ROWS=len(self.sst2_rows),
                                              OFFICIAL_TRAIN_LABEL_COUNTS=sst_counts,
                                              PILOT_SIZE=48, CALIBRATION_SIZE=16))
        settings.enter_context(patch.multiple(pe8, AMAZON=_pinned_amazon(self.amazon_path),
                                              _AMAZON_TRAIN_PER_LABEL=32, _PER_LABEL=_SPLITS))

    def test_exact_selection_holdout_exclusion_and_joint_vocab(self):
        original = tarfile.TarFile.extractfile
        opened = []

        def only_train(tar, member):
            self.assertEqual(member.name, pe8.AMAZON_TRAIN_MEMBER)
            opened.append(member.name)
            return original(tar, member)

        with patch.object(tarfile.TarFile, 'extractfile', only_train):
            bundles = pe8.prepare_sources(self.sst2_path, self.amazon_path)
        self.assertEqual(opened, [pe8.AMAZON_TRAIN_MEMBER])
        self.assertEqual(set(bundles), {'sst2', 'amazon'})
        formal = data.prepare(self.sst2_path, stage='formal', pilot_size=48, calibration_size=16)
        formal_ids = {name: set(getattr(formal, name).ids.tolist()) for name in _SPLITS}
        self.assertLess(formal_ids['calibration'], formal_ids['train'])
        eligible_sst = {**formal_ids, 'train': formal_ids['train'] - formal_ids['calibration']}

        def sst_row(row_id):
            sentence, label = self.sst2_rows[row_id - 2]
            return row_id, label, data.normalize(sentence)

        sst_candidates = {name: [sst_row(i) for i in ids] for name, ids in eligible_sst.items()}
        amazon_candidates = [(i, int(label) - 1, data.normalize(body.replace(r'\n', ' ')))
                             for i, (label, _, body) in enumerate(self.amazon_rows)]
        candidates = {'sst2': sst_candidates, 'amazon': dict.fromkeys(_SPLITS, amazon_candidates)}
        expected = {domain: _oracle(domain, pools, _SPLITS) for domain, pools in candidates.items()}
        token_lookup = {domain: {i: (label, tokens) for rows in pools.values() for i, label, tokens in rows}
                        for domain, pools in candidates.items()}
        vocab = data.build_vocab(token_lookup[domain][i][1] for domain in expected for i in expected[domain]['train'])
        self.assertIn('sstcommon', vocab)
        self.assertIn('amazoncommon', vocab)
        self.assertFalse(any(token.startswith('forbiddentitle') for token in vocab))
        self.assertIs(bundles['sst2'].vocab, bundles['amazon'].vocab)
        for domain, bundle in bundles.items():
            self.assertEqual(bundle.vocab, vocab)
            self.assertEqual(bundle.vocab_size, len(vocab))
            self.assertEqual(bundle.metadata['protocol']['per_label'], _SPLITS)
            self.assertEqual(bundle.fingerprint, hashlib.sha256(data._json_bytes(bundle.metadata)).hexdigest())
            self.assertEqual(bundle.metadata, json.loads(json.dumps(bundle.metadata)))
            seen_tokens = set()
            for name, quota in _SPLITS.items():
                with self.subTest(domain=domain, split=name):
                    split = getattr(bundle, name)
                    ids = expected[domain][name]
                    stats = bundle.metadata['splits'][name]
                    self.assertEqual(ids, split.ids.tolist())
                    self.assertEqual(ids, stats['ids'])
                    self.assertEqual(stats['ids_sha256'], hashlib.sha256(data._json_bytes(ids)).hexdigest())
                    self.assertEqual(stats['label_counts'], {'0': quota, '1': quota})
                    self.assertEqual(stats['empty_rows'], 0)
                    self.assertEqual(stats['oov_tokens'], int(split.tokens.eq(data.UNK_ID).sum()))
                    self.assertEqual(split.labels.tolist(), [token_lookup[domain][i][0] for i in ids])
                    for index, i in enumerate(ids):
                        tokens = token_lookup[domain][i][1]
                        self.assertNotIn(tokens, seen_tokens)
                        self.assertTrue(tokens)
                        seen_tokens.add(tokens)
                        ids_and_mask = data.encode_tokens(tokens, vocab)
                        self.assertEqual((split.tokens[index].tolist(), split.mask[index].tolist()), ids_and_mask)
        self.assertEqual(bundles['sst2'].metadata['source']['formal_pool_ids_sha256'],
                         {name: formal.metadata['splits'][name]['ids_sha256'] for name in _SPLITS})
        self.assertTrue(set(bundles['sst2'].train.ids.tolist()).isdisjoint(formal_ids['calibration']))
        self.assertEqual(bundles['amazon'].metadata['source']['raw_sha256'], pe8.AMAZON['sha256'])
        self.assertEqual(bundles['amazon'].metadata['source']['member'], pe8.AMAZON_TRAIN_MEMBER)

    def test_streaming_cutoff_survives_all_opposite_label_conflicts(self):
        quotas = {'train': 2, 'valid': 1, 'calibration': 1}
        # Label 0 first sees four overlapping texts; each is already selected by
        # label 1 by the time label 0 considers it. Its last usable row is at 2K.
        label_a = ['one', 'two', 'own one', 'own two', 'three', 'own three', 'four', 'own four',
                   'unused', 'UNUSED']
        label_b = ['one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
        records = [('1', 'ignored', body) for body in label_a] + [('2', 'ignored', body) for body in label_b]
        # Assign all shared representatives of label 1 before any competing
        # label 0 row so they win in each block, including the later blocks.
        ranking = [*range(10, 14), *range(0, 10), *range(14, 20)]
        rank = {row_id: i for i, row_id in enumerate(ranking)}
        lookup = [(i, int(y) - 1, data.normalize(text)) for i, (y, _, text) in enumerate(records)]
        # Cross-class block boundaries matter: use an adversarial independent
        # full-sort oracle, and verify every row was hashed just once.
        with patch.multiple(pe8, _PER_LABEL=quotas, _AMAZON_TRAIN_PER_LABEL=10), \
             patch.object(pe8, '_rank', side_effect=lambda _, i: rank[i]) as rank_calls, \
             patch(__name__ + '._rank', side_effect=lambda _, i: (rank[i], i)):
            expected = _oracle('amazon', dict.fromkeys(quotas, lookup), quotas)
            actual = pe8._amazon_records(io.StringIO(_csv(records)), lambda: False)
        self.assertEqual(rank_calls.call_count, len(lookup))
        self.assertEqual(expected['calibration'], [7, 13])
        self.assertEqual({name: [r.id for r in rows] for name, rows in actual.items()}, expected)

    def test_lowest_distinct_handles_replacement_eviction_and_ties(self):
        pool = pe8._LowestDistinct(2)
        for rank, row_id, text in [(15, 1, 'ａ'), (14, 2, 'b'), (13, 3, 'a'), (12, 4, 'Ａ'),
                                   (12, 5, 'b'), (11, 6, '\u2003'), (12, 7, 'c'), (10, 8, 'D')]:
            pool.offer(rank, row_id, text)
        self.assertEqual(list(pool.queue()), [(10, 8, ('d',)), (12, 4, ('a',))])

    def test_shortfall_raises_without_relaxing_exact_dedup(self):
        quotas = {'train': 2, 'valid': 1, 'calibration': 1}
        records = [('1', f'title{i}', 'A' if i % 2 else 'ａ') for i in range(6)]
        records += [('2', f'title{i}', f'other{i}') for i in range(6)]
        with patch.multiple(pe8, _PER_LABEL=quotas, _AMAZON_TRAIN_PER_LABEL=6):
            with self.assertRaisesRegex(ValueError, 'amazon train: insufficient distinct nonempty label 0'):
                pe8._amazon_records(io.StringIO(_csv(records)), lambda: False)

    def test_freeze_roundtrip_and_reject_tampering_without_raw_files(self):
        bundles = pe8.prepare_sources(self.sst2_path, self.amazon_path)
        stream = io.BytesIO()
        torch.save(pe8.freeze_sources(bundles), stream)
        stream.seek(0)
        with patch.object(Path, 'open', side_effect=AssertionError('unexpected raw file read')):
            payload = torch.load(stream, map_location='cpu', weights_only=True)
            restored = pe8.thaw_sources(payload)
        self.assertIs(restored['sst2'].vocab, restored['amazon'].vocab)
        for domain, bundle in bundles.items():
            self.assertEqual(bundle.fingerprint, restored[domain].fingerprint)
            self.assertEqual(bundle.vocab, restored[domain].vocab)
            self.assertEqual(bundle.metadata, restored[domain].metadata)
            for name in _SPLITS:
                for field in ('ids', 'labels', 'tokens', 'mask'):
                    self.assertTrue(getattr(getattr(bundle, name), field).equal(
                        getattr(getattr(restored[domain], name), field)))
        payload['domains']['amazon']['splits']['valid']['tokens'][0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'encoded digest'):
            pe8.thaw_sources(payload)
        snapshot = pe8.freeze_sources(bundles)
        snapshot['domains']['amazon']['metadata']['source']['raw_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'provenance or fingerprint'):
            pe8.thaw_sources(snapshot)

    def test_digests_and_unsafe_names_fail_before_opening_members(self):
        with patch.object(tarfile, 'open', side_effect=AssertionError('digest gate bypassed')):
            with patch.dict(pe8.AMAZON, sha256='0' * 64):
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    pe8.prepare_sources(self.sst2_path, self.amazon_path)
            with patch.object(data, 'OFFICIAL_TRAIN_SHA256', '0' * 64):
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    pe8.prepare_sources(self.sst2_path, self.amazon_path)
        with patch.object(Path, 'open', side_effect=AssertionError('unexpected open')):
            with self.assertRaisesRegex(ValueError, 'not training sources'):
                pe8.prepare_sources(self.folder / 'test.tsv', self.amazon_path)
            with self.assertRaisesRegex(ValueError, 'Expected the original'):
                pe8._amazon_source(self.folder / 'test.csv', lambda: False)
            self.assertIsNone(pe8.prepare_sources(self.sst2_path, self.amazon_path, stopped=lambda: True))

    def test_unique_regular_train_member_required(self):
        for items, message in [([], 'missing train member'),
                               ([(pe8.AMAZON_TRAIN_MEMBER, None)], 'unique regular member'),
                               ([(pe8.AMAZON_TRAIN_MEMBER, self.train_csv)] * 2, 'unique regular member')]:
            with self.subTest(message=message):
                _archive(self.amazon_path, [(_TEST_MEMBER, b'\xff'), *items])
                with patch.object(pe8, 'AMAZON', _pinned_amazon(self.amazon_path)):
                    with self.assertRaisesRegex(ValueError, message):
                        pe8._amazon_source(self.amazon_path, lambda: False)

    def test_malformed_records_class_counts_and_mid_parse_cancel(self):
        text = io.StringIO('"1","title","body"\n"3","oops","body"\n')
        with self.assertRaisesRegex(ValueError, 'Malformed Amazon train CSV record 1'):
            pe8._amazon_records(text, lambda: False)
        with self.assertRaisesRegex(ValueError, 'label counts differ'):
            pe8._amazon_records(io.StringIO('"1","title","body"\n'), lambda: False)
        stopped = iter((False, True))
        self.assertIsNone(pe8._amazon_records(io.StringIO('"1","title","body"\nmalformed'),
                                              lambda: next(stopped)))

    def test_release_constants_are_not_fixture_defaults(self):
        self.assertEqual(pe8.VERSION, 'PE8-pilot-v1')
        self.assertEqual(pe8.AMAZON_TRAIN_MEMBER, 'amazon_review_polarity_csv/train.csv')
