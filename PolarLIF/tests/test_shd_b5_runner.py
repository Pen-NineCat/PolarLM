"""B5 stage isolation, exact CUDA resume, and the prespecified decision logic."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from dataclasses import asdict
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ptc_lif import shd_b5 as b5
from ptc_lif.shd_b5_train import B5Config, GATES, MaskedCache, Paused, train


class TinyCache:
    kind, fingerprint, steps, channels = "train", "tiny", 5, 4
    labels = np.array([0, 1, 0, 1, 0, 1, 1, 0])
    train_ids, val_ids = np.arange(6), np.arange(6, 8)

    def batch(self, ids, device):
        features = torch.sin(torch.arange(8 * 5 * 4, dtype=torch.float32) * 3).reshape(8, 5, 4)
        return features[ids].to(device).transpose(0, 1), torch.from_numpy(self.labels[ids]).to(device)


class RunnerTest(unittest.TestCase):
    def test_plan_has_exact_stages(self):
        self.assertEqual([(c.seed, c.gate) for c in b5.PILOT], [(100, g) for g in GATES])
        self.assertEqual([(c.seed, c.gate) for c in b5.FORMAL], [(s, g) for s in range(10) for g in GATES])
        for config in (*b5.PILOT, *b5.FORMAL):
            self.assertEqual((config.epochs, config.batch_size, config.gain, config.reset), (60, 128, 4, "mixed"))

    def test_pilot_requires_every_exposure_and_event_floor(self):
        rows = [{"config": asdict(c), "validation": {"correct": 307, "n": 1225},
                 "exposure_passed": True, "active_seconds": 42} for c in b5.PILOT]
        self.assertTrue(b5.pilot_decision(rows)["passed"])
        rows[0]["validation"]["correct"] = 306
        self.assertFalse(b5.pilot_decision(rows)["passed"])
        rows[0]["validation"]["correct"] = 307
        rows[1]["exposure_passed"] = False
        self.assertFalse(b5.pilot_decision(rows)["passed"])

    def test_test_path_not_opened_before_validation_replay(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(b5, "load_cache") as load:
            args = SimpleNamespace(out=Path(tmp), cache=Path("guarded.npz"))
            with patch.object(b5, "_require_pilot"):
                with self.assertRaises(FileNotFoundError):
                    b5._official(args, "p", "cuda:0", lambda: None)
                b5._write_json(args.out / "formal-complete.json", {"plan_sha256": "p", "runs": [{}]*30})
                with self.assertRaises((FileNotFoundError, KeyError, ValueError)):
                    b5._official(args, "p", "cuda:0", lambda: None)
            load.assert_not_called()

    def test_ci_practical_thresholds_and_exposure_veto(self):
        def outcome(diff, exposure=True):
            rows = [{"event": 1000, "spike_sign": 1000 + delta, "residual_sign": 1000} for delta in diff]
            return b5.summary(rows, b5.TEST_N, exposure)["statistical_outcome"]
        self.assertEqual(outcome([12]*10), "spike_sign_practical_advantage")
        self.assertEqual(outcome([-12]*10), "residual_sign_practical_advantage")
        self.assertEqual(outcome([11]*10), "approximately_equivalent_in_this_setting")
        self.assertEqual(outcome([40, -40]*5), "inconclusive_at_preregistered_practical_margin")
        self.assertEqual(outcome([12]*10, False), "exposure_inadequate_for_mechanism_claim")

    def test_mask_binding_preserves_id_order(self):
        data = MaskedCache(TinyCache(), hidden=3)
        _, _, a = data.batch([4, 1, 6], "cpu")
        _, _, b = data.batch([6, 1, 4], "cpu")
        self.assertTrue(torch.equal(a, b.flip(1)))
        self.assertIsNone(data.batch([4], "cpu", reset="standard")[2])
        self.assertEqual(data.manifest, MaskedCache(TinyCache(), hidden=3).manifest)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_resume_is_exact(self):
        deterministic = torch.are_deterministic_algorithms_enabled()
        precision = torch.get_float32_matmul_precision()
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        self.addCleanup(torch.use_deterministic_algorithms, deterministic)
        self.addCleanup(torch.set_float32_matmul_precision, precision)
        data, device = MaskedCache(TinyCache(), hidden=3), torch.device("cuda:0")
        for gate in GATES:
            with self.subTest(gate=gate), tempfile.TemporaryDirectory() as tmp:
                config = B5Config(gate, 100, epochs=3, batch_size=2, channels=4, hidden=3, classes=2)
                root = Path(tmp)
                params = dict(data=data, device=device, plan="test", every=1)
                uninterrupted = train(config, run_dir=root/"full", **params)
                for pause_on in (2, 4):  # Mid-training vs. first validation batch.
                    with self.subTest(pause_on=pause_on):
                        polls = iter(range(100))
                        run_dir = root / f"pause{pause_on}"
                        with self.assertRaisesRegex(Paused, "simulation"):
                            train(config, run_dir=run_dir,
                                  stop=lambda: "simulation" if next(polls) == pause_on - 1 else None, **params)
                        resumed = train(config, run_dir=run_dir, **params)
                        for key in ("history", "epoch", "best_epoch", "best_correct", "global_step"):
                            self.assertEqual(uninterrupted[key], resumed[key])
                        for key in ("model", "best_model", "optimizer"):
                            self.assert_state_equal(uninterrupted[key], resumed[key])
                        with self.assertRaisesRegex(ValueError, "checkpoint binding differs"):
                            train(config, run_dir=run_dir, **(params | {"plan": "different"}))

    def assert_state_equal(self, a, b):
        if isinstance(a, torch.Tensor):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_state_equal(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for left, right in zip(a, b):
                self.assert_state_equal(left, right)
        else:
            self.assertEqual(a, b)
