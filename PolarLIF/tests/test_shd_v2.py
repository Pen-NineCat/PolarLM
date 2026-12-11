"""Synthetic unit tests for standalone SHD PolarLIF v2 harness (calibration, tying, replay)."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from ptc_lif.shd_data import SHDCache
from ptc_lif.shd_train import RunConfig as V1RunConfig, _Classifier as V1Classifier
from ptc_lif.shd_v2 import (
    SHDV2Classifier,
    V2RunConfig,
    calibrate_knee_from_shared,
    diagnose_model,
    train_one,
)


def _tiny_cache(n_train: int = 12, n_val: int = 6, steps: int = 10, channels: int = 16, classes: int = 4) -> SHDCache:
    class _SmallCache(SHDCache):
        steps = 10
        channels = 16

    rng = np.random.default_rng(2026)
    n_total = n_train + n_val
    bits = rng.integers(0, 2, size=(n_total, steps * channels), dtype=np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="little")
    labels = (np.arange(n_total) % classes).astype(np.int64)
    ids = np.arange(n_total, dtype=np.int64)
    return _SmallCache(
        kind="train",
        fingerprint="synth-shd-v2",
        labels=labels,
        train_ids=ids[:n_train],
        val_ids=ids[n_train:],
        dropped_events=0,
        _packed=packed,
    )


class SHDV2Tests(unittest.TestCase):
    def test_v2_shared_matches_v1_shared_bit_identically_at_step0(self) -> None:
        v1_cfg = V1RunConfig("shared", seed=100, gain=4.0, channels=16, hidden=8, classes=4)
        v2_cfg = V2RunConfig("shared", seed=100, gain=4.0, channels=16, hidden=8, classes=4)
        m1 = V1Classifier(v1_cfg)
        m2 = SHDV2Classifier(v2_cfg)
        torch.manual_seed(0)
        x = (torch.rand(10, 4, 16) > 0.7).float()
        with torch.no_grad():
            torch.testing.assert_close(m2(x), m1(x), rtol=0, atol=0)

    def test_train_calibrate_and_mid_replay_pipeline(self) -> None:
        cache = _tiny_cache()
        dev = torch.device("cpu")
        shared_cfg = V2RunConfig("shared", seed=100, gain=2.0, epochs=2, batch_size=6, channels=16, hidden=8, classes=4)
        rec_s, m_s = train_one(shared_cfg, cache, dev)
        self.assertEqual(rec_s["params"], 16 * 8 + 8 + 8 * 4 + 4)
        self.assertAlmostEqual(rec_s["diagnostics"]["replay_on_minus_mid_pp"], 0.0, places=6)

        knee_m, cal_sum = calibrate_knee_from_shared(m_s, cache, dev, max_samples=12, batch_size=6)
        self.assertEqual(knee_m.shape, (8,))
        self.assertTrue((knee_m > 0).all())
        self.assertEqual(cal_sum["n_samples"], 12)

        for variant in ("magnitude_pwl", "polarity"):
            cfg = V2RunConfig(variant, seed=100, gain=2.0, epochs=2, batch_size=6, channels=16, hidden=8, classes=4)
            rec, model = train_one(cfg, cache, dev, knee_m=(knee_m if variant == "magnitude_pwl" else 0.5))
            self.assertEqual(rec["params"], 16 * 8 + 2 * 8 + 8 * 4 + 4)
            d = diagnose_model(model, cache, [int(i) for i in cache.val_ids], 6, dev)
            self.assertTrue(0.0 <= d["carry_exposure"]["pos_frac_mean"] <= 1.0)
            if variant == "magnitude_pwl":
                self.assertIn("outer_frac_mean", d["carry_exposure"])

    def test_3c_latch_train_calibrate_and_event_preserving_mid_replay(self) -> None:
        cache = _tiny_cache()
        dev = torch.device("cpu")
        ev_cfg = V2RunConfig("event", seed=100, gain=2.0, epochs=2, batch_size=6, channels=16, hidden=8, classes=4)
        rec_e, m_e = train_one(ev_cfg, cache, dev, clip_foreach=False)
        self.assertEqual(rec_e["params"], 16 * 8 + 2 * 8 + 8 * 4 + 4)
        self.assertAlmostEqual(rec_e["diagnostics"]["replay_on_minus_mid_pp"], 0.0, places=6)
        self.assertIn("f_mean", rec_e["diagnostics"]["retentions"])

        knee_m, _ = calibrate_knee_from_shared(m_e, cache, dev, max_samples=12, batch_size=6)
        for variant in ("magnitude_pwl_latch", "polarity_latch"):
            cfg = V2RunConfig(variant, seed=100, gain=2.0, epochs=2, batch_size=6, channels=16, hidden=8, classes=4)
            rec, model = train_one(
                cfg, cache, dev, knee_m=(knee_m if variant == "magnitude_pwl_latch" else 0.5), clip_foreach=False
            )
            self.assertEqual(rec["params"], 16 * 8 + 3 * 8 + 8 * 4 + 4)
            d = diagnose_model(model, cache, [int(i) for i in cache.val_ids], 6, dev)
            self.assertIn("beta_diff_fired_mean", d["retentions"])


if __name__ == "__main__":
    unittest.main()
