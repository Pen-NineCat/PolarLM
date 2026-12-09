import unittest

import torch

from ptc_lif.fast_weights import recall


A0_ENCODINGS = ("binary", "ternary")
A0_RULES = ("add", "delta")


class FastWeightRecallTests(unittest.TestCase):
    @staticmethod
    def collision_episode() -> tuple[torch.Tensor, torch.Tensor]:
        keys = torch.tensor([[1, -1, 0], [1, 0, -1]])
        return keys, torch.eye(2, dtype=torch.float64)

    def test_information_collision_readouts_and_metrics(self):
        keys, values = self.collision_episode()
        expected = {
            ("binary", "add"): ([[1, 1], [1, 1]], 0.5, 1.0),
            ("binary", "delta"): ([[0, 1], [0, 1]], 0.5, 1.0),
            ("ternary", "add"): ([[1, 0.5], [0.5, 1]], 1.0, 0.25),
            ("ternary", "delta"): ([[0.75, 0.5], [0, 1]], 1.0, 0.15625),
        }
        for (encoding, rule), (readouts, accuracy, error) in expected.items():
            with self.subTest(encoding=encoding, rule=rule):
                actual = recall(keys, values, keys, encoding=encoding, rule=rule)
                torch.testing.assert_close(
                    actual, values.new_tensor(readouts), rtol=0, atol=1e-15
                )
                # argmax breaks ties by first class, not by query index.
                correct = actual.argmax(dim=-1) == values.argmax(dim=-1)
                self.assertEqual(correct.double().mean().item(), accuracy)
                mean_squared_l2 = (actual - values).square().sum(dim=-1).mean()
                self.assertAlmostEqual(mean_squared_l2.item(), error, places=14)

    def test_intentional_same_key_overwrite_follows_write_order(self):
        keys = torch.tensor([[-3, 2, 4], [-3, 2, 4]])
        first_order = torch.eye(2, dtype=torch.float64)
        for encoding in A0_ENCODINGS:
            for rule in A0_RULES:
                for values in (first_order, first_order.flip(0)):
                    with self.subTest(encoding=encoding, rule=rule, values=values):
                        actual = recall(
                            keys, values, keys[:1], encoding=encoding, rule=rule
                        )
                        expected = values.sum(dim=0) if rule == "add" else values[-1]
                        torch.testing.assert_close(
                            actual, expected[None], rtol=0, atol=1e-15
                        )

    def test_nonnegative_orthogonal_control_has_no_encoding_effect(self):
        keys = torch.tensor([[2, 0, 3, 0], [0, 9, 0, 4]])
        queries = torch.tensor([[101, 0, 2, 0], [0, 1, 0, 100]])
        values = torch.eye(2, dtype=torch.float64)
        for rule in A0_RULES:
            with self.subTest(rule=rule):
                binary = recall(keys, values, queries, encoding="binary", rule=rule)
                ternary = recall(keys, values, queries, encoding="ternary", rule=rule)
                torch.testing.assert_close(binary, ternary, rtol=0, atol=0)
                torch.testing.assert_close(binary, values, rtol=0, atol=1e-15)

    def test_encoded_zero_keys_are_skipped_and_zero_queries_read_zero(self):
        keys = torch.tensor([[0, 1, -2], [0, 0, 0], [-2, 0, 0]])
        # A truly skipped write never reads its non-finite sentinel value.
        values = torch.tensor(
            [[1, 0], [float("nan"), float("inf")], [0, 1]], dtype=torch.float64
        )
        for encoding in A0_ENCODINGS:
            for rule in A0_RULES:
                with self.subTest(encoding=encoding, rule=rule):
                    actual = recall(keys, values, keys, encoding=encoding, rule=rule)
                    expected = values.new_tensor(
                        [[1, 0], [0, 0], [0, 0] if encoding == "binary" else [0, 1]]
                    )
                    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-15)
                    # The negative-only raw row also becomes zero in binary.
                    zero_rows = [1, 2] if encoding == "binary" else [1]
                    zeros = actual[zero_rows]
                    torch.testing.assert_close(zeros, torch.zeros_like(zeros), rtol=0, atol=0)

    def test_episodes_do_not_share_state(self):
        keys, values = self.collision_episode()
        for encoding in A0_ENCODINGS:
            for rule in A0_RULES:
                with self.subTest(encoding=encoding, rule=rule):
                    populated = recall(keys, values, keys, encoding=encoding, rule=rule)
                    self.assertGreater(populated.abs().sum().item(), 0)
                    empty = recall(
                        keys[:0], values[:0], keys, encoding=encoding, rule=rule
                    )
                    torch.testing.assert_close(
                        empty, torch.zeros_like(values), rtol=0, atol=0
                    )

    def test_reordered_and_repeated_queries_read_the_same_final_weights(self):
        keys, values = self.collision_episode()
        order = [1, 1, 0]
        for encoding in A0_ENCODINGS:
            for rule in A0_RULES:
                with self.subTest(encoding=encoding, rule=rule):
                    baseline = recall(keys, values, keys, encoding=encoding, rule=rule)
                    reordered = recall(
                        keys, values, keys[order], encoding=encoding, rule=rule
                    )
                    torch.testing.assert_close(
                        reordered, baseline[order], rtol=0, atol=1e-15
                    )

    def test_unsigned_position_control_matches_ternary_in_this_probe(self):
        keys, values = self.collision_episode()
        for rule in A0_RULES:
            with self.subTest(rule=rule):
                ternary = recall(keys, values, keys, encoding="ternary", rule=rule)
                unsigned = recall(keys, values, keys, encoding="unsigned", rule=rule)
                torch.testing.assert_close(unsigned, ternary, rtol=0, atol=1e-15)

    def test_uses_values_dtype_and_encodes_before_casting(self):
        tiny = torch.finfo(torch.float64).tiny  # Would become zero in float32.
        keys = torch.tensor([[tiny, -tiny]], dtype=torch.float64)
        values = torch.tensor([[0.25, 0.75]], dtype=torch.float32)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = recall(keys, values, keys, encoding="ternary", rule="delta")
        torch.testing.assert_close(actual, values)


if __name__ == "__main__":
    unittest.main()
