"""Policy and queue tests; no official SHD files or GPU work are needed."""

from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ptc_lif import shd
from ptc_lif.shd_power import PowerStatus, StopController


class PowerTests(unittest.TestCase):
    def test_reserve_pauses_only_without_ac_and_latches(self):
        now = [0.0]
        battery = [PowerStatus(True, 12, True)]
        controller = StopController(None, 15, clock=lambda: now[0], read_power=lambda: battery[0])
        self.assertIsNone(controller())
        battery[0] = PowerStatus(False, 12, True)
        now[0] = 5.0
        self.assertIn("12%", controller())
        battery[0] = PowerStatus(True, 99, True)
        self.assertIn("12%", controller())

    def test_deadline_and_ctrl_c_are_cooperative(self):
        now = [100.0]
        read = lambda: PowerStatus(None, None, None)
        controller = StopController(0.5, 15, clock=lambda: now[0], read_power=read)
        self.assertIsNone(controller())
        now[0] = 130.0
        self.assertIn("time limit", controller())
        uncapped = StopController(None, 15, read_power=read)
        self.assertIn("--max-minutes", uncapped())
        requested = StopController(10, 15)
        requested._signal(signal.SIGINT, None)
        self.assertIn("SIGINT", requested())


class RunnerTests(unittest.TestCase):
    def test_lock_released_for_next_invocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with shd._output_lock(out):
                with self.assertRaisesRegex(RuntimeError, "Cannot lock"):
                    with shd._output_lock(out):
                        pass
            with shd._output_lock(out):
                pass

    def test_pilot_resumes_one_run_and_formal_freezes_before_test(self):
        calls = []
        current_failure = [("shared", 101, 1)]

        def fake_train(config, *, cache, run_dir, device, should_stop, checkpoint_every):
            key = (config.variant, config.seed, config.gain)
            calls.append(key)
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "latest.pt").touch()
            if current_failure and key == current_failure[0]:
                current_failure.pop()
                return {"status": "paused", "epoch": 1, "best_val_accuracy": 0.6}
            return {"status": "complete", "epoch": 60,
                    "best_val_accuracy": 0.8 if config.gain in (1, 2) else 0.7}

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            options = dict(cache=object(), device="cpu", stop=lambda: None, every=10)
            with patch("ptc_lif.shd_train.run_training", side_effect=fake_train):
                self.assertFalse(shd._pilot(out, **options))
                self.assertFalse((out / "pilot-complete.json").exists())
                self.assertTrue(shd._pilot(out, **options))
                self.assertEqual(calls.count(("shared", 100, 1)), 1)
                self.assertEqual(calls.count(("shared", 101, 1)), 2)
                self.assertEqual(len(calls), 16)  # 9 gain runs + 6 confirmations + 1 pause
                selection = shd._read_json(out / "pilot-complete.json")
                self.assertEqual(selection["selected_gain"], 1)  # Tie breaks to lower gain.
                with self.assertRaisesRegex(ValueError, "--freeze-pilot"):
                    shd._formal(out, freeze=False, **options)
                self.assertTrue(shd._formal(out, freeze=True, **options))
                self.assertTrue(shd._formal(out, freeze=False, **options))
                self.assertEqual(len(calls), 46)  # Exactly 30 additional runs.

            pending_pause = [True]

            def fake_test(config, **_options):
                if config.variant == "event" and pending_pause:
                    pending_pause.pop()
                    return {"status": "paused", "accuracy": None, "count": 0}
                accuracy = {"shared": 0.75, "event": 0.8, "polarity": 0.81}[config.variant]
                return {"status": "complete", "accuracy": accuracy, "count": 10}

            with patch("ptc_lif.shd_train.evaluate_test", side_effect=fake_test) as evaluate:
                test = dict(cache=SimpleNamespace(fingerprint="test-a"), device="cpu", stop=lambda: None)
                self.assertFalse(shd._test(out, **test))
                self.assertFalse((out / "test-summary.json").exists())
                self.assertTrue(shd._test(out, **test))
                summary = shd._read_json(out / "test-summary.json")
                self.assertAlmostEqual(summary["polarity_minus_event_pp"]["mean"], 1)
                self.assertTrue(shd._test(out, **test))
                self.assertEqual(evaluate.call_count, 31)  # One evaluation was paused and retried.
                test["cache"].fingerprint = "test-b"
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    shd._test(out, **test)

    def test_cli_does_not_load_test_data_before_formal_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(command="test", cache=Path("unused"), out=Path(tmp))
            with patch("ptc_lif.shd_data.load_cache") as load_cache:
                with self.assertRaisesRegex(ValueError, "before opening"):
                    shd._run_command(args, lambda: None)
                load_cache.assert_not_called()


if __name__ == "__main__":
    unittest.main()
