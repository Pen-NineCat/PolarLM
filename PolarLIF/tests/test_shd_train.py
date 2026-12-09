"""Tiny CPU tests of SHD batch durability, resumption, and test isolation."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from ptc_lif.shd_train import RunConfig, evaluate_test, load_best, run_training


class TinyCache:
    steps = 4
    channels = 3

    def __init__(self, *, kind="train", fingerprint="tiny-v1"):
        self.kind = kind
        self.fingerprint = fingerprint
        self.labels = torch.arange(9, dtype=torch.long) % 2
        data = torch.arange(self.steps * len(self.labels) * self.channels)
        self.inputs = ((data.reshape(self.steps, len(self.labels), self.channels) % 13)
                       < 5).float()
        self.train_ids = (0, 2, 4, 7, 8) if kind == "train" else ()
        self.val_ids = (1, 3, 5, 6) if kind == "train" else ()
        self.train_batches = []
        self.val_batches = []
        self.test_batches = []

    def batch(self, ids, device):
        ids = tuple(ids)
        if self.kind == "test":
            self.test_batches.append(ids)
        elif all(sample in self.train_ids for sample in ids):
            self.train_batches.append(ids)
        elif all(sample in self.val_ids for sample in ids):
            self.val_batches.append(ids)
        else:
            raise AssertionError("a batch accessed data outside the requested split")
        return self.inputs[:, list(ids), :].to(device), self.labels[list(ids)].to(device)


def latest(run_dir):
    return torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=True)


class TestSHDTraining(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = RunConfig(variant="polarity", seed=103, gain=2, epochs=2,
                                batch_size=2, channels=3, hidden=3, classes=2)

    def train(self, name, cache, **kwargs):
        return run_training(kwargs.pop("config", self.config), cache=cache,
                            run_dir=self.root / name, device=kwargs.pop("device", "cpu"),
                            **kwargs)

    def assert_tree_equal(self, actual, expected):
        self.assertIs(type(actual), type(expected))
        if isinstance(actual, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(actual, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key in actual:
                self.assert_tree_equal(actual[key], expected[key])
        elif isinstance(actual, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected):
                self.assert_tree_equal(a, b)
        else:
            self.assertEqual(actual, expected)

    def test_paused_mid_training_and_validation_resume_exactly(self):
        full_cache = TinyCache()
        full = self.train("full", full_cache)
        self.assertEqual(full["status"], "complete")
        self.assertEqual(full["epoch"], 2)
        self.assertEqual(full["global_step"], 6)
        self.assertTrue(0 <= full["best_val_accuracy"] <= 1)
        self.assertAlmostEqual(sum(full["best_spike_rates"].values()), 1.0)
        self.assertTrue(all(0 <= rate <= 1 for rate in full["best_spike_rates"].values()))

        first = TinyCache()
        paused = self.train("resumed", first, should_stop=lambda: (
            "battery" if len(first.train_batches) == 1 else None
        ))
        self.assertEqual((paused["status"], paused["stop_reason"], paused["epoch"],
                          paused["global_step"], paused["best_val_accuracy"]),
                         ("paused", "battery", 0, 1, None))
        partial = latest(self.root / "resumed")
        self.assertEqual((partial["epoch"], partial["next_batch"], partial["train_examples"]),
                         (0, 1, 2))
        self.assertTrue(partial["optimizer"]["state"])

        # Resume with unrelated ambient RNG state; no stochastic state is needed.
        with torch.random.fork_rng(devices=[]):
            torch.rand(20)
            second = TinyCache()
            paused_val = self.train("resumed", second, should_stop=lambda: (
                "SIGINT" if second.val_batches else None
            ))
        self.assertEqual((paused_val["status"], paused_val["stop_reason"],
                          paused_val["epoch"], paused_val["global_step"],
                          paused_val["history"]), ("paused", "SIGINT", 0, 3, []))
        self.assertEqual(first.train_batches + second.train_batches, full_cache.train_batches[:3])
        self.assertEqual(second.val_batches, full_cache.val_batches[:1])
        partial = latest(self.root / "resumed")
        self.assertEqual((partial["next_batch"], partial["train_examples"]), (3, 5))

        third = TinyCache()
        resumed = self.train("resumed", third)
        self.assertEqual(third.train_batches, full_cache.train_batches[3:])
        self.assertEqual(third.val_batches, full_cache.val_batches)
        self.assertEqual(resumed, full)
        self.assert_tree_equal(latest(self.root / "resumed"), latest(self.root / "full"))

        empty = TinyCache()
        self.assertEqual(self.train("resumed", empty, should_stop=lambda: "battery"), full)
        self.assertEqual(empty.train_batches + empty.val_batches, [])

    def test_interval_checkpoint_contains_real_updates_and_recovers_after_loss(self):
        cache = TinyCache()
        previous = None

        def sudden_exit():
            nonlocal previous
            if not cache.train_batches:
                previous = latest(self.root / "lost")
            elif len(cache.train_batches) == 3:
                raise RuntimeError("simulated sudden loss between checkpoints")
            return None

        with self.assertRaisesRegex(RuntimeError, "simulated sudden loss"):
            self.train("lost", cache, should_stop=sudden_exit, checkpoint_every=2)
        state = latest(self.root / "lost")
        self.assertEqual((previous["status"], previous["global_step"], previous["history"]),
                         ("running", 0, []))
        self.assertEqual(previous["optimizer"]["state"], {})
        self.assertEqual((state["status"], state["epoch"], state["global_step"],
                          state["next_batch"], state["train_examples"]),
                         ("running", 0, 2, 2, 4))
        self.assertTrue(all(s["step"].item() == 2 for s in state["optimizer"]["state"].values()))
        self.assertFalse(torch.equal(state["model"]["head.weight"],
                                     previous["model"]["head.weight"]))
        self.assertEqual(cache.val_batches, [])

        resumed_cache = TinyCache()
        self.train("lost", resumed_cache, checkpoint_every=2)
        self.assertEqual(resumed_cache.train_batches[0], cache.train_batches[-1])
        self.train("full", TinyCache())
        self.assert_tree_equal(latest(self.root / "lost"), latest(self.root / "full"))

    def test_failed_checkpoint_keeps_previous_complete_file(self):
        cache = TinyCache()
        self.train("atomic", cache, should_stop=lambda: "battery")
        path = self.root / "atomic" / "latest.pt"
        previous = path.read_bytes()

        def fail_save(state, stream):
            stream.write(b"incomplete archive")
            raise OSError("simulated incomplete write")

        with patch("ptc_lif.shd_train.torch.save", side_effect=fail_save):
            with self.assertRaisesRegex(OSError, "simulated incomplete write"):
                self.train("atomic", cache, checkpoint_every=1)
        self.assertEqual(path.read_bytes(), previous)
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.assertEqual(latest(path.parent)["global_step"], 0)

    def test_resume_rejects_incompatible_inputs_before_reading_batches(self):
        cache = TinyCache()
        self.train("mismatch", cache, should_stop=lambda: "battery")
        before = (self.root / "mismatch" / "latest.pt").read_bytes()
        with self.assertRaisesRegex(ValueError, "config"):
            self.train("mismatch", cache, config=replace(self.config, lr=0.002))
        changed_cache = TinyCache(fingerprint="incompatible-split")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.train("mismatch", changed_cache)
        with self.assertRaisesRegex(ValueError, "device"):
            self.train("mismatch", cache, device="cuda:0")
        self.assertEqual(cache.train_batches + cache.val_batches, [])
        self.assertEqual(changed_cache.train_batches + changed_cache.val_batches, [])
        self.assertEqual((self.root / "mismatch" / "latest.pt").read_bytes(), before)

    def test_initial_weights_match_variants_and_gain_only_scales_input(self):
        original_rng = torch.get_rng_state()
        states = {}
        for variant in ("shared", "event", "polarity"):
            self.train(variant, TinyCache(), config=replace(self.config, variant=variant),
                       should_stop=lambda: "battery")
            states[variant] = latest(self.root / variant)
        self.train("gain1", TinyCache(), config=replace(self.config, gain=1),
                   should_stop=lambda: "battery")
        self.assertTrue(torch.equal(torch.get_rng_state(), original_rng))
        baseline = states["shared"]["model"]
        for variant in ("event", "polarity"):
            for key, value in baseline.items():
                self.assertTrue(torch.equal(states[variant]["model"][key], value))
            self.assertEqual(states[variant]["optimizer"]["param_groups"][1]["weight_decay"], 0)
        self.assertEqual(baseline["head.bias"].count_nonzero().item(), 0)
        self.assertEqual(states["polarity"]["model"]["neuron.f"].count_nonzero().item(), 0)
        self.assertEqual(states["polarity"]["model"]["neuron.d"].count_nonzero().item(), 0)
        gain1 = latest(self.root / "gain1")["model"]
        self.assertTrue(torch.equal(2 * gain1["input.weight"], baseline["input.weight"]))
        self.assertTrue(torch.equal(gain1["head.weight"], baseline["head.weight"]))

    def test_best_is_earliest_on_tie_and_test_is_explicit(self):
        train_cache = TinyCache()
        # Identical inputs and balanced labels guarantee a 1/2 accuracy tie.
        train_cache.inputs[:, list(train_cache.val_ids), :] = 0
        train_cache.labels[list(train_cache.val_ids)] = torch.tensor([0, 1, 0, 1])
        test_cache = TinyCache(kind="test")
        run_dir = self.root / "tie"
        with self.assertRaisesRegex(ValueError, "train.*cache"):
            self.train("tie", test_cache)
        first_epoch = self.train("tie", train_cache, should_stop=lambda: (
            "battery" if len(train_cache.val_batches) == 2 and
            latest(run_dir)["epoch"] == 1 else None
        ))
        self.assertEqual(first_epoch["epoch"], 1)
        self.assertEqual(first_epoch["status"], "paused")
        best_at_one = dict(latest(run_dir)["model"])
        with self.assertRaisesRegex(ValueError, "completed"):
            evaluate_test(self.config, cache=test_cache, run_dir=run_dir, device="cpu")
        self.assertEqual(test_cache.test_batches, [])
        result = self.train("tie", train_cache)
        self.assertEqual(result["best_epoch"], 1)
        self.assertEqual([row["val_accuracy"] for row in result["history"]], [0.5, 0.5])
        self.assert_tree_equal(best_at_one, latest(run_dir)["best_model"])
        self.assert_tree_equal(dict(load_best(run_dir).state_dict()), best_at_one)

        with self.assertRaisesRegex(ValueError, "test.*cache"):
            evaluate_test(self.config, cache=train_cache, run_dir=run_dir, device="cpu")
        paused_test = evaluate_test(self.config, cache=test_cache, run_dir=run_dir,
                                    device="cpu", should_stop=lambda: (
                                        "battery" if test_cache.test_batches else None
                                    ))
        self.assertEqual(paused_test, {"status": "paused", "accuracy": None,
                                       "count": 0, "stop_reason": "battery"})
        self.assertEqual(test_cache.test_batches, [(0, 1)])
        test_cache = TinyCache(kind="test")
        tested = evaluate_test(self.config, cache=test_cache, run_dir=run_dir, device="cpu")
        self.assertEqual(tested["status"], "complete")
        self.assertEqual(tested["count"], 9)
        self.assertTrue(0 <= tested["accuracy"] <= 1)
        self.assertEqual([i for batch in test_cache.test_batches for i in batch], list(range(9)))


if __name__ == "__main__":
    unittest.main()
