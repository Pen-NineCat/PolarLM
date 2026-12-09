import hashlib
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import torch

from polarenc import data


def _fixture(path, rows, *, newline="\n"):
    text = newline.join(["sentence\tlabel", *(f"{s}\t{y}" for s, y in rows), ""])
    path.write_bytes(text.encode("utf-8"))
    return path


def _text_rows():
    return [
        ("ＡBC same group", 0), ("abc  SAME group", 1),
        ("prefix tailone one", 0), ("prefix tailtwo two", 1),
        (" \u2003 ", 1), ('"literal" g1', 0),
        *((f"common g{k} tail{k}", k % 2) for k in range(2, 24)),
    ]


def _oracle(rows, pool, salt, fraction, *, proper=False):
    """Direct prefix search using Fraction, independent of implementation arithmetic."""
    grouped = {}
    for row_id in pool:
        sentence, _ = rows[row_id - 2]
        key = json.dumps(data.normalize(sentence), ensure_ascii=False, separators=(",", ":")).encode()
        grouped.setdefault(key, []).append(row_id)
    groups = sorted(grouped, key=lambda key: (hashlib.sha256(salt + key).digest(), key))
    totals = [sum(rows[i - 2][1] == y for i in pool) for y in (0, 1)]

    def evaluate(k):
        ids = sorted(i for key in groups[:k] for i in grouped[key])
        objective = sum(
            abs(Fraction(sum(rows[i - 2][1] == y for i in ids), n) - fraction)
            for y, n in enumerate(totals) if n
        )
        return objective, k, ids

    return min(evaluate(k) for k in range(1, len(groups) + 1 - proper))[2]


class DataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def assert_split(self, split, summary, rows, expected_ids, vocab, max_len):
        self.assertEqual(split.ids.tolist(), expected_ids)
        self.assertEqual(split.ids.shape, (len(expected_ids),))
        self.assertEqual(split.labels.shape, split.ids.shape)
        self.assertEqual(split.tokens.shape, (len(expected_ids), max_len))
        self.assertEqual(split.mask.shape, split.tokens.shape)
        for tensor in (split.ids, split.labels, split.tokens, split.mask):
            self.assertEqual(tensor.device.type, "cpu")
            self.assertEqual(tensor.dtype, torch.bool if tensor is split.mask else torch.long)
        self.assertTrue(split.mask.equal(split.tokens.ne(data.PAD_ID)))
        self.assertTrue(split.mask.any(dim=1).all())

        original = [rows[i - 2] for i in expected_ids]
        normalized = [data.normalize(s) for s, _ in original]
        encoded = [[vocab.get(t, data.UNK_ID) for t in seq[:max_len]] or [data.UNK_ID] for seq in normalized]
        self.assertEqual(split.tokens.tolist(), [ids + [data.PAD_ID] * (max_len - len(ids)) for ids in encoded])
        self.assertEqual(split.labels.tolist(), [y for _, y in original])
        id_json = json.dumps(expected_ids, separators=(",", ":")).encode()
        label_counts = {str(y): sum(label == y for _, label in original) for y in (0, 1)}
        unknown = int(split.tokens.eq(data.UNK_ID).sum())
        empty = sum(not seq for seq in normalized)
        expected = {
            "rows": len(original),
            "raw_tokens": sum(map(len, normalized)),
            "valid_tokens": int(split.mask.sum()),
            "pad_tokens": int((~split.mask).sum()),
            "empty_rows": empty,
            "truncated_rows": sum(len(seq) > max_len for seq in normalized),
            "truncated_tokens": sum(max(0, len(seq) - max_len) for seq in normalized),
            "unknown_tokens": unknown,
            "oov_tokens": unknown - empty,
            "label_counts": label_counts,
            "majority_label_rows": max(label_counts.values()),
            "ids_sha256": hashlib.sha256(id_json).hexdigest(),
        }
        self.assertEqual({k: summary[k] for k in expected}, expected)

    def test_normalize_vocab_and_encoder(self):
        text = " ＨeLLo__１２  Straße—猫９+💡 café e\u0301 ;\u200dİ  "
        self.assertEqual(
            data.normalize(text),
            ("hello", "_", "_", "12", "strasse", "—", "猫9", "+", "💡", "café", "é", ";", "i"),
        )
        self.assertEqual(data.normalize('"literal"'), ('"', 'literal', '"'))
        self.assertEqual(data.normalize("\u2003\u200d "), ())
        vocab = data.build_vocab([("é", "b", "z", "z"), ("a", "b")])
        self.assertEqual(list(vocab.items()), [("<pad>", 0), ("<unk>", 1), ("b", 2), ("z", 3), ("a", 4), ("é", 5)])
        self.assertEqual(data.encode_tokens((), vocab, max_len=3), ([1, 0, 0], [True, False, False]))
        self.assertEqual(data.encode_tokens(("a", "missing"), vocab, max_len=3), ([4, 1, 0], [True, True, False]))
        self.assertEqual(data.encode_tokens(("a", "missing", "z"), vocab, max_len=2), ([4, 1], [True, True]))

    def test_vocab_cap_and_lexical_tiebreak(self):
        tokens = [f"w{i:05d}" for i in range(data.MAX_VOCAB_SIZE)]
        vocab = data.build_vocab([tokens[::-1]])
        self.assertEqual(len(vocab), data.MAX_VOCAB_SIZE)
        self.assertEqual(list(vocab)[2:], tokens[:-2])

    def test_group_prefixes_and_stage_reuse(self):
        rows = _text_rows()
        path = _fixture(self.tmp / "fixture.tsv", rows, newline="\r\n")
        all_ids = list(range(2, len(rows) + 2))
        cfg = {"max_len": 2, "pilot_size": 7, "calibration_size": 3}
        valid_ids = _oracle(rows, all_ids, b"20261207\0", Fraction(1, 10), proper=True)
        internal_ids = sorted(set(all_ids).difference(valid_ids))
        pilot_ids = _oracle(rows, internal_ids, b"20261207\0pilot\0", Fraction(7, len(internal_ids)))
        cal_ids = _oracle(rows, pilot_ids, b"20261207\0calibration\0", Fraction(3, len(pilot_ids)))

        pilot = data.prepare_fixture(path, **cfg)
        formal = data.prepare_fixture(path, stage="formal", **cfg)
        for got, train_ids in ((pilot, pilot_ids), (formal, internal_ids)):
            expected_vocab = data.build_vocab(data.normalize(rows[i - 2][0]) for i in train_ids)
            self.assertEqual(got.vocab, expected_vocab)
            self.assertEqual(got.vocab_size, len(got.vocab))
            self.assertEqual(got.metadata["source"]["conflict_groups"], 1)
            self.assertEqual(got.metadata["source"]["conflict_rows"], 2)
            self.assertEqual(got.metadata["source"]["groups"], len(rows) - 1)
            self.assertEqual(got.metadata["source"]["raw_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(got.metadata["internal_valid_target"]["target_fraction"], [1, 10])
            for name, ids in (("train", train_ids), ("valid", valid_ids), ("calibration", cal_ids)):
                self.assert_split(getattr(got, name), got.metadata["splits"][name], rows, ids, got.vocab, 2)
            indices = torch.searchsorted(got.train.ids, got.calibration.ids)
            self.assertTrue(got.train.ids[indices].equal(got.calibration.ids))
            self.assertTrue(got.train.tokens[indices].equal(got.calibration.tokens))
        self.assertTrue(set(formal.train.ids.tolist()).isdisjoint(formal.valid.ids.tolist()))
        self.assertEqual(2 in valid_ids, 3 in valid_ids)
        self.assertTrue(set(pilot.vocab).issubset(formal.vocab))
        self.assertNotEqual(pilot.vocab, formal.vocab)
        self.assertFalse(pilot.calibration.tokens.equal(formal.calibration.tokens))
        self.assertNotEqual(pilot.fingerprint, formal.fingerprint)

    def test_shortest_tie_and_group_key_tie(self):
        # Every hash collides, all groups have one member, and the 10% goal is 1.5.
        # Choose one group rather than two, and choose the smallest complete key.
        real_hash = hashlib.sha256

        class Collision:
            def __init__(self, payload):
                self.payload = payload

            def digest(self):
                return bytes(32)

            def hexdigest(self):
                return real_hash(self.payload).hexdigest()

        rows = [(f"word {k:02d}", 1) for k in reversed(range(15))]
        with patch.object(data.hashlib, "sha256", Collision):
            bundle = data.prepare_fixture(_fixture(self.tmp / "fixture.tsv", rows))
        self.assertEqual(bundle.valid.ids.tolist(), [16])
        self.assertEqual(bundle.train.ids.tolist(), list(range(2, 16)))
        self.assertTrue(bundle.calibration.ids.equal(bundle.train.ids))
        self.assertEqual(bundle.metadata["internal_valid_target"]["label_share_delta"], {"0": None, "1": [-5, 150]})

    def test_fingerprint_stable_for_copy_but_changes_with_bytes_or_encoding(self):
        rows = _text_rows()
        path = _fixture(self.tmp / "train.tsv", rows)
        copy = _fixture(self.tmp / "fixture.tsv", rows)
        crlf = _fixture(self.tmp / "crlf.tsv", rows, newline="\r\n")
        first = data.prepare_fixture(path, max_len=2)
        repeated = data.prepare(copy, max_len=2, allow_fixture=True)
        self.assertEqual(first.fingerprint, repeated.fingerprint)
        self.assertEqual(len(first.fingerprint), 64)
        self.assertEqual(first.metadata, repeated.metadata)
        self.assertEqual(first.metadata, json.loads(json.dumps(first.metadata)))
        self.assertNotEqual(first.fingerprint, data.prepare_fixture(crlf, max_len=2).fingerprint)
        self.assertNotEqual(first.fingerprint, data.prepare_fixture(path, max_len=3).fingerprint)

    def test_production_source_gate_rejects_names_without_opening(self):
        with patch.object(Path, "read_bytes", side_effect=AssertionError("non-training path opened")):
            for filename in ("dev.tsv", "test.tsv", "Dev.TSV"):
                with self.subTest(filename=filename):
                    with self.assertRaisesRegex(ValueError, "not training sources"):
                        data.prepare(self.tmp / filename)
                    with self.assertRaisesRegex(ValueError, "not training sources"):
                        data.prepare_fixture(self.tmp / filename)
            with self.assertRaisesRegex(ValueError, "user-specified"):
                data.prepare(self.tmp / "different.tsv")

            # Simulate a resolved held-out alias without requiring symlink permissions.
            with patch.object(Path, "resolve", return_value=self.tmp / "dev.tsv"):
                with self.assertRaisesRegex(ValueError, "not training sources"):
                    data.prepare(self.tmp / "train.tsv")

    def test_original_train_shape_and_checksum_required(self):
        path = _fixture(self.tmp / "train.tsv", _text_rows())
        with self.assertRaisesRegex(ValueError, "67,349"):
            data.prepare(path)
        # Matching name, header, row count and class counts is not authentication.
        neg, pos = data.OFFICIAL_TRAIN_LABEL_COUNTS
        path.write_bytes(b"sentence\tlabel\n" + b"fake negative\t0\n" * neg + b"fake positive\t1\n" * pos)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            data.prepare(path)

    def test_fixture_opens_only_explicit_input(self):
        source = _fixture(self.tmp / "fixture.tsv", _text_rows()).resolve()
        real_read = Path.read_bytes
        with patch.object(Path, "read_bytes", autospec=True, side_effect=real_read) as read:
            data.prepare_fixture(source)
        read.assert_called_once_with(source)

    def test_fixture_parser_is_strict(self):
        cases = (
            (b"index\tsentence\n0\tx\n", "exact TSV header"),
            (b"sentence\tlabel\nmissing label\n", "line 2"),
            (b"sentence\tlabel\nextra\tcolumn\t0\n", "line 2"),
            (b"sentence\tlabel\ninvalid label\t2\n", "line 2"),
            (b"sentence\tlabel\nspaced label\t0 \n", "line 2"),
            (b"sentence\tlabel\nfirst\t0\n\xff\t1\n", "line 3: invalid UTF-8"),
            (b"sentence\tlabel\nfirst\t0\n\nlast\t1\n", "line 3"),
            (b"sentence\tlabel\nX\t0\nx\t1\n", "two distinct normalized text groups"),
        )
        path = self.tmp / "fixture.tsv"
        for raw, error in cases:
            with self.subTest(error=error, raw=raw):
                path.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, error):
                    data.prepare_fixture(path)

    def test_bad_configuration_fails_before_any_read(self):
        cases = (
            ({"stage": "test"}, "stage"), ({"max_len": 0}, "max_len"),
            ({"pilot_size": 1.5}, "pilot_size"), ({"calibration_size": True}, "calibration_size"),
            ({"allow_fixture": 1}, "allow_fixture"),
        )
        for kwargs, error in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, error):
                    data.prepare(self.tmp / "train.tsv", **kwargs)
