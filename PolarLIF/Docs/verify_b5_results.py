"""Independently check B5 artifacts and print concise pilot/formal/test results.

Usage: .venv/Scripts/python.exe Docs/verify_b5_results.py [results/shd-b5]
Only reads JSON reports and frozen local files. Does not load data or models.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import stdev

GATES = ("event", "spike_sign", "residual_sign")
CELLS = ("negative_negative", "negative_positive", "positive_negative", "positive_positive")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(a, b):
    return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11)


def verify_exposure(report):
    numerator, denominator = [0.0, 0.0], [0.0, 0.0]
    counts, masses = [0] * 4, [0.0] * 4
    effective = 0
    for channel in report["per_channel"]:
        c = [channel["counts"][key] for key in CELLS]
        m = [channel["masses"][key] for key in CELLS]
        per_sign = [(m[j] + m[j + 1]) for j in (0, 2)]
        for j in range(4):
            counts[j] += c[j]
            masses[j] += m[j]
        criterion = min(c) >= 128 and all(
            0.2 <= fraction <= 0.8 for fraction in (
                c[1] / (c[0] + c[1]), c[2] / (c[2] + c[3]),
                m[1] / per_sign[0], m[2] / per_sign[1]))
        require(criterion == channel["effective"], "channel classification differs")
        effective += criterion
        for j in range(2):
            denominator[j] += per_sign[j]
            if criterion:
                numerator[j] += per_sign[j]
    require(effective == report["effective_channels"], "effective channel total differs")
    require(sum(counts) == report["denominators"]["nonzero_fired"], "exposure count total differs")
    for key, count, mass in zip(CELLS, counts, masses):
        row = report["cells"][key]
        require(row["positions"] == count and compare(row["mass"], mass), f"exposure cell differs: {key}")
    fractions = []
    for sign, num, den in zip(("negative", "positive"), numerator, denominator):
        fraction = num / den if den else None
        fractions.append(fraction)
        row = report["mass_coverage"][sign]
        require(compare(row["effective_mass"], num) and compare(row["total_mass"], den),
                f"mass coverage differs: {sign}")
        require(row["fraction"] is None if fraction is None else compare(row["fraction"], fraction),
                f"mass coverage fraction differs: {sign}")
    passed = all(f is not None and f >= 0.8 for f in fractions)
    require(passed == report["passed"], "exposure outcome differs")
    return fractions


def verify_runs(out, stage, manifest, expected_seeds):
    expected = [(seed, gate) for seed in expected_seeds for gate in GATES]
    observed = [(row["config"]["seed"], row["config"]["gate"]) for row in manifest["runs"]]
    require(expected == observed, f"{stage}: incomplete or out-of-order matrix")
    rows = []
    for (seed, gate), run in zip(expected, manifest["runs"]):
        path = out / stage / f"seed{seed}-{gate}"
        for name, key in (("latest.pt", "checkpoint_sha256"), ("training.json", "training_sha256"),
                          ("validation.json", "validation_sha256")):
            require(digest(path / name) == run[key], f"artifact hash mismatch: {path / name}")
        validation = read(path / "validation.json")
        training = read(path / "training.json")
        correct = [item["validation"]["correct"] for item in training["history"]]
        best, epoch = max(correct), correct.index(max(correct)) + 1
        require(len(correct) == 60 and best == run["validation"]["correct"] and epoch == run["best_epoch"],
                f"epoch selection differs: {path}")
        e = validation["exposure"]
        coverage = verify_exposure(e)
        require(e["passed"] == run["exposure_passed"], f"incorrect exposure summary: {path}")
        if stage == "formal" and gate != "event":
            replay = validation["replay"]
            fixed, closed = replay["fixed_state"], replay["closed_loop"]
            require(closed["baseline_correct"] == best, f"closed-loop baseline differs: {path}")
            for control in fixed["controls"].values():
                require(control["spike_changes"] == control["potential_changes"] == control["beta_changes"] == 0,
                        f"gate-swap negative control failed: {path}")
            for key, cell in fixed["cells"].items():
                matrix = cell["transitions"]
                require(sum(map(sum, matrix)) == cell["positions"] == e["cells"][key]["positions"],
                        f"replay transition partition differs: {path}")
                require(sum(matrix[i][j] for i in range(3) for j in range(3) if i != j) == cell["spike_changes"],
                        f"replay transition count differs: {path}")
        else:
            require(validation["replay"] is None, f"unexpected replay: {path}")
        rows.append({"seed": seed, "gate": gate, "best_val_correct": best, "best_epoch": epoch,
                     "exposure_passed": e["passed"], "effective_channels": e["effective_channels"],
                     "negative_positive_mass_coverage": coverage,
                     "four_cell_counts": [e["cells"][key]["positions"] for key in CELLS],
                     "fired_zero_residual": e["denominators"]["fired_zero_residual"],
                     "training_active_seconds": training["active_seconds"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=Path("results/shd-b5"))
    out = parser.parse_args().out
    freeze = read(out / "freeze.json")
    root = Path(__file__).resolve().parent.parent
    for name, expected in freeze["settings"]["sources"].items():
        require(digest(root / name) == expected, f"frozen source has changed: {name}")
    pilot = read(out / "pilot-decision.json")
    report = {"pilot": verify_runs(out, "pilot", pilot, [100])}
    event_floor = report["pilot"][0]["best_val_correct"] * 4 >= 1225
    require(event_floor == pilot["event_floor_passed"], "pilot event floor differs")
    require((event_floor and all(r["exposure_passed"] for r in report["pilot"])) == pilot["passed"],
            "pilot decision differs")
    report["pilot_passed"] = pilot["passed"]
    formal_path = out / "formal-complete.json"
    if formal_path.exists():
        formal = read(formal_path)
        rows = verify_runs(out, "formal", formal, range(10))
        report["formal"] = rows
        exposure = all(r["exposure_passed"] for r in rows)
        require(exposure == formal["all_exposure_passed"], "formal exposure decision differs")
        test_path = out / "test-summary.json"
        if test_path.exists():
            summary = read(test_path)
            counts = [{gate: read(out / "formal" / f"seed{seed}-{gate}" / "test.json")["correct"]
                       for gate in GATES} for seed in range(10)]
            require(counts == summary["correct_per_seed_0_to_9"], "official test counts differ")
            diffs = [(row["spike_sign"] - row["residual_sign"]) / 22.64 for row in counts]
            avg = sum(diffs) / 10
            half_width = 2.2621571628540993 * stdev(diffs) / math.sqrt(10)
            original = summary["primary_spike_sign_minus_residual_sign"]
            require(compare(avg, original["mean_pp"]) and all(compare(a, b) for a, b in
                    zip((avg - half_width, avg + half_width), original["ci95_pp"])), "primary estimate differs")
            report["test"] = summary
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
