"""Synthetic-only acceptance tests for the token/position codebook."""

import unittest

import torch

from polarenc.model import quantize
from polarenc.slot_collision import Codebook


def _report(denominator=0, types=0, event_groups=0, event_pairs=0, signed_groups=0,
            signed_pairs=0, split=0, event_positions=0, signed_positions=0):
    return {
        "denominator": denominator,
        "event_colliding_types": types,
        "event_collision_groups": event_groups,
        "event_collision_pairs": event_pairs,
        "signed_collision_groups": signed_groups,
        "signed_collision_pairs": signed_pairs,
        "event_pairs_split_by_sign": split,
        "positions_with_event_collisions": event_positions,
        "positions_with_signed_collisions": signed_positions,
    }


class CodebookTests(unittest.TestCase):
    def test_slot_sign_resolution_and_joint_counts_across_real_forwards(self):
        a = ((2, -2, 0), (0, 0, 2))
        raw_codes = {
            (0, 1): a,
            (0, 2): ((-2, -2, 0), (0, 0, 2)),
            (0, 3): ((2, -2, 0), (0, 0, -2)),
            (0, 4): ((2, 0, -2), (0, 2, 0)),
            (1, 1): ((0, 0, 0), (0, 0, 2)),
            (1, 8): ((0, 0, 0), (0, 0, 2)),
            (1, 9): ((0, 0, 0), (0, 2, 0)),
            (2, 11): a,  # Matches a code only at a different position.
        }
        batches = (
            [[1, 1, 11], [2, 8, 0], [3, 9, 0], [4, 0, 0]],
            [[1, 8, 0], [2, 1, 0], [0, 99, 11]],
        )
        expected = {
            "type_count": 8,
            "token_occurrences": 13,
            "slots": [
                _report(9, 6, 2, 6, 2, 4, 2, 2, 2),
                _report(9, 5, 2, 4, 2, 2, 2, 2, 2),
            ],
            "joint": _report(9, 5, 2, 4, 1, 1, 3, 2, 1),
        }
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for device in devices:
            with self.subTest(device=device):
                book = Codebook()
                for batch in batches:
                    ids = torch.tensor(batch, device=device)
                    valid = (ids != 0) & (ids != 99)
                    # Exercise both packed bytes in 10 channels and the zero
                    # fill in the partially used byte. Nonzero PAD input is masked.
                    raw = torch.full((2, *ids.shape, 10), 2.0)
                    for row, entries in enumerate(batch):
                        for pos, token in enumerate(entries):
                            if (pos, token) in raw_codes:
                                raw[:, row, pos] = 0
                                raw[:, row, pos, [0, 8, 9]] = torch.tensor(raw_codes[pos, token], dtype=raw.dtype)
                    theta = torch.ones(2, device=device)
                    codes, _ = quantize(raw.to(device), valid, theta, theta / 2, "signed")
                    before = codes.clone()
                    book.add(ids, valid, codes)
                    torch.testing.assert_close(codes, before, rtol=0, atol=0)
                self.assertEqual(book.summarize(), expected)
                self.assertEqual(book.summarize(), expected)  # Read-only snapshot.

    def test_exact_codes_at_different_positions_do_not_collide(self):
        book = Codebook()
        ids = torch.tensor([[1, 2], [0, 1]])
        valid = ids != 0
        codes = torch.tensor([[[[1], [1]], [[0], [-1]]]])
        book.add(ids, valid, codes)
        # At p=1 the types have identical events but opposing signs. Neither
        # p=1 type forms an additional pair with UNK at p=0.
        report = _report(1, 2, 1, 1, 0, 0, 1, 1, 0)
        self.assertEqual(book.summarize(), {
            "type_count": 3, "token_occurrences": 3, "slots": [report], "joint": report,
        })

    def test_repeat_conflict_within_and_between_batches_is_not_committed(self):
        book = Codebook()
        ids = torch.tensor([[1], [1]])
        valid = torch.ones_like(ids, dtype=torch.bool)
        codes = torch.tensor([[[[1]], [[-1]]]])
        empty = book.summarize()
        with self.assertRaisesRegex(ValueError, "position=0, token_id=1"):
            book.add(ids, valid, codes)
        self.assertEqual(book.summarize(), empty)
        book.add(ids, valid, codes.abs())
        before = book.summarize()
        self.assertEqual(before["token_occurrences"], 2)
        self.assertEqual(before["type_count"], 1)
        self.assertEqual(before["joint"], _report())
        with self.assertRaisesRegex(ValueError, "position=0, token_id=1"):
            book.add(torch.tensor([[3], [1]]), valid, codes)
        self.assertEqual(book.summarize(), before)

    def test_mask_and_pad_exclusion_and_strict_ternary_values(self):
        book = Codebook()
        ids = torch.tensor([[0, 9, 1]])
        valid = torch.tensor([[True, False, True]])
        codes = torch.tensor([[[[float("nan")], [float("inf")], [0.0]]]])
        book.add(ids, valid, codes)
        expected = {"type_count": 1, "token_occurrences": 1, "slots": [_report()], "joint": _report()}
        self.assertEqual(book.summarize(), expected)
        for bad in (0.999999, -1.000001, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                codes[0, 0, 2, 0] = bad
                with self.assertRaisesRegex(ValueError, "exactly -1, 0 or \\+1"):
                    book.add(ids, valid, codes)
                self.assertEqual(book.summarize(), expected)
        unsigned = torch.tensor([[[[0], [0], [255]]]], dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "exactly -1, 0 or \\+1"):
            book.add(ids, valid, unsigned)

    def test_empty_book_and_stable_slot_shape(self):
        book = Codebook()
        self.assertEqual(book.summarize(), {
            "type_count": 0, "token_occurrences": 0, "slots": [], "joint": _report(),
        })
        ids = torch.zeros((1, 2), dtype=torch.long)
        valid = ids != 0
        book.add(ids, valid, torch.zeros(2, 1, 2, 3))
        expected = {"type_count": 0, "token_occurrences": 0, "slots": [_report(), _report()], "joint": _report()}
        self.assertEqual(book.summarize(), expected)
        with self.assertRaisesRegex(ValueError, "same \\(T,C\\)"):
            book.add(ids, valid, torch.zeros(2, 1, 2, 4))
        self.assertEqual(book.summarize(), expected)


if __name__ == "__main__":
    unittest.main()
