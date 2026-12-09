"""A1 批量读回与秩一追加的 A0 对照和解析验证。"""

import unittest

import torch

from ptc_lif.fast_weights import _encode_and_normalize, recall
from ptc_lif.fast_weights_batch import append_readout, recall_batched


ENCODINGS = ("binary", "ternary", "unsigned")
RULES = ("add", "delta")


def stacked_recall(keys, values, queries, *, encoding, rule):
    return torch.stack([
        recall(k, v, q, encoding=encoding, rule=rule)
        for k, v, q in zip(keys, values, queries, strict=True)
    ])


class FastWeightBatchTests(unittest.TestCase):
    def test_matches_a0_with_repeated_writes_and_reordered_queries(self):
        rng = torch.Generator().manual_seed(2026)
        keys = torch.randint(-3, 4, (4, 9, 7), generator=rng)
        keys[:, -1] = keys[:, 0]
        queries = keys[:, [4, 0, 3, 4, 2, 7]]
        values = torch.randn(4, 9, 3, generator=rng, dtype=torch.float64)
        for dtype in (torch.float32, torch.float64):
            v = values.to(dtype=dtype)
            for encoding in ENCODINGS:
                for rule in RULES:
                    with self.subTest(dtype=dtype, encoding=encoding, rule=rule):
                        expected = stacked_recall(keys, v, queries, encoding=encoding, rule=rule)
                        actual = recall_batched(keys, v, queries, encoding=encoding, rule=rule)
                        self.assertEqual(actual.shape, (4, 6, 3))
                        torch.testing.assert_close(actual, expected)

    def test_empty_writes_return_exact_zeros(self):
        keys = torch.empty((2, 0, 3), dtype=torch.int64)
        values = torch.empty((2, 0, 4), dtype=torch.float64)
        queries = torch.tensor([[[0, 0, 0], [0, 1, -2]], [[1, 0, 0], [-5, 0, 0]]])
        for encoding in ENCODINGS:
            for rule in RULES:
                with self.subTest(encoding=encoding, rule=rule):
                    actual = recall_batched(keys, values, queries, encoding=encoding, rule=rule)
                    torch.testing.assert_close(actual, values.new_zeros(2, 2, 4), rtol=0, atol=0)

    def test_signs_and_skipped_nonfinite_values(self):
        values = torch.tensor(
            [[[2, 1], [float("nan"), float("inf")]], [[5, 7], [11, 13]]],
            dtype=torch.float64,
        )
        queries = torch.tensor([[[2, 0], [-3, 0], [0, 0]]]).expand(2, -1, -1)
        for encoding in ENCODINGS:
            # 二值条件下用负键触发编码后的零行，其余条件下用原始零键。
            skipped = -1 if encoding == "binary" else 0
            keys = torch.tensor([[[1, 0], [skipped, 0]], [[-2, 0], [3, 0]]])
            for rule in RULES:
                with self.subTest(encoding=encoding, rule=rule):
                    if encoding == "binary":
                        expected = [[[2, 1], [0, 0], [0, 0]], [[11, 13], [0, 0], [0, 0]]]
                    elif encoding == "ternary":
                        x, y = (6, 6) if rule == "add" else (11, 13)
                        expected = [[[2, 1], [-2, -1], [0, 0]], [[x, y], [-x, -y], [0, 0]]]
                    else:
                        x, y = (16, 20) if rule == "add" else (11, 13)
                        expected = [[[2, 1], [2, 1], [0, 0]], [[x, y], [x, y], [0, 0]]]
                    actual = recall_batched(keys, values, queries, encoding=encoding, rule=rule)
                    torch.testing.assert_close(actual, values.new_tensor(expected), rtol=0, atol=0)

    def test_zero_queries_read_zero_even_with_nonfinite_active_write(self):
        keys = torch.tensor([[[1, 0]], [[1, 0]]])
        values = torch.tensor([[[float("inf"), 3]], [[1, 2]]])
        queries = torch.tensor([[[0, 0], [1, 0]], [[0, 0], [1, 0]]])
        for rule in RULES:
            with self.subTest(rule=rule):
                expected = stacked_recall(keys, values, queries, encoding="ternary", rule=rule)
                actual = recall_batched(keys, values, queries, encoding="ternary", rule=rule)
                torch.testing.assert_close(actual, expected, equal_nan=True)
                torch.testing.assert_close(actual[:, 0], values.new_zeros(2, 2), rtol=0, atol=0)

    def test_values_dtype_survives_autocast_and_encoding_precedes_cast(self):
        tiny = torch.finfo(torch.float64).tiny
        keys = torch.tensor([[[tiny, -tiny]], [[-tiny, tiny]]], dtype=torch.float64)
        for dtype in (torch.float32, torch.float64):
            values = torch.tensor([[[0.25, 0.75]], [[-0.5, 0.125]]], dtype=dtype)
            for rule in RULES:
                with self.subTest(dtype=dtype, rule=rule):
                    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                        actual = recall_batched(keys, values, keys, encoding="ternary", rule=rule)
                    torch.testing.assert_close(actual, values)

    def test_append_signed_overlap_has_analytic_readout(self):
        predictions = torch.tensor([[[1, 2], [-1, -2], [0, 0]]], dtype=torch.float64)
        similarities = predictions.new_tensor([[-1, 1, 0]])
        index = torch.tensor([1])
        values = predictions.new_tensor([[3, 5]])
        expected = {
            "add": [[[-2, -3], [2, 3], [0, 0]]],
            "delta": [[[-3, -5], [3, 5], [0, 0]]],
        }
        for rule in RULES:
            with self.subTest(rule=rule):
                actual = append_readout(predictions, similarities, index, values, rule=rule)
                torch.testing.assert_close(actual, predictions.new_tensor(expected[rule]), rtol=0, atol=0)

    def check_append_against_explicit_write(self, device):
        queries = torch.tensor(
            [
                [[-1, 0, 1], [1, 1, 0], [0, 1, 0], [0, 0, 0]],
                [[0, 1, -1], [0, -1, 1], [-1, 0, 0], [0, 0, 0]],
                [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, -1, 0]],
            ],
            device=device,
        )
        keys = queries[:, [0, 2, 1]]
        values = torch.tensor(
            [[[2, 1], [9, 2], [0, 3]], [[-2, 7], [2, 4], [3, 1]], [[0, 1], [2, 1], [1, 2]]],
            device=device,
            dtype=torch.float64,
        )
        index = torch.tensor([1, 2, 0], device=device)
        probe_keys = queries[torch.arange(3, device=device), index, :].unsqueeze(1)
        new = values.new_tensor([[4, 5], [-6, 4], [float("nan"), float("inf")]])
        for encoding in ENCODINGS:
            q = _encode_and_normalize(queries, encoding, values.dtype)
            probe = _encode_and_normalize(probe_keys, encoding, values.dtype)
            similarities = torch.bmm(q, probe.transpose(1, 2)).squeeze(-1)
            for rule in RULES:
                with self.subTest(device=device, encoding=encoding, rule=rule):
                    before = recall_batched(keys, values, queries, encoding=encoding, rule=rule)
                    actual = append_readout(before, similarities, index, new, rule=rule)
                    expected = stacked_recall(
                        torch.cat((keys, probe_keys), dim=1),
                        torch.cat((values, new.unsqueeze(1)), dim=1),
                        queries,
                        encoding=encoding,
                        rule=rule,
                    )
                    torch.testing.assert_close(actual, expected)

    def test_append_matches_explicit_write(self):
        self.check_append_against_explicit_write("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_append_and_batched_recall_match_a0_on_cuda(self):
        self.check_append_against_explicit_write("cuda")


if __name__ == "__main__":
    unittest.main()
