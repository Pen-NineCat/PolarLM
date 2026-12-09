"""Pool descriptive SHD B5 validation replay counts after formal sealing (no test data)."""

import argparse
import json
from pathlib import Path
from statistics import mean

from verify_b5_results import CELLS, digest, read, require


def replay_summary(out, formal, gate):
    rows = [run for run in formal["runs"] if run["config"]["gate"] == gate]
    require([row["config"]["seed"] for row in rows] == list(range(10)), f"incomplete replay set: {gate}")
    expected_all, flips, validated = 0, 0, 0
    original_correct, swapped_correct = 0, 0
    beta_gap, closed_pp, margins = [], [], {}
    cells = {key: {"n": 0, "spike_changes": 0, "abs_delta_u_sum": 0.0,
                   "baseline_threshold_margin_sum": 0.0, "transitions": [[0] * 3 for _ in range(3)]}
             for key in CELLS}
    for row in rows:
        seed = row["config"]["seed"]
        path = out / "formal" / f"seed{seed}-{gate}" / "validation.json"
        require(digest(path) == row["validation_sha256"], f"validation audit hash differs: {path}")
        report = read(path)
        exp, replay = report["exposure"], report["replay"]
        fixed, closed = replay["fixed_state"], replay["closed_loop"]
        expected_all += exp["denominators"]["positions_with_successors"]
        validated += closed["n"]
        flips += closed["prediction_flips"]
        original_correct += closed["baseline_correct"]
        swapped_correct += closed["swapped_correct"]
        closed_pp.append((closed["swapped_correct"] - closed["baseline_correct"]) * 100 / closed["n"])
        beta_gap.extend(map(abs, fixed["beta_plus_minus_by_channel"]))
        for name, statistics in closed["score_margins"].items():
            aggregate = margins.setdefault(name, dict.fromkeys(statistics, 0.0))
            for statistic, value in statistics.items():
                aggregate[statistic] += value["sum"]
        for name, control in fixed["controls"].items():
            require(not any(control[k] for k in ("spike_changes", "potential_changes", "beta_changes")),
                    f"{name} control failed: {path}")
        for name, cell in fixed["cells"].items():
            pooled = cells[name]
            pooled["n"] += cell["positions"]
            pooled["spike_changes"] += cell["spike_changes"]
            pooled["abs_delta_u_sum"] += cell["abs_delta_u"]["sum"]
            pooled["baseline_threshold_margin_sum"] += cell["baseline_threshold_margin"]["sum"]
            for i in range(3):
                for j in range(3):
                    pooled["transitions"][i][j] += cell["transitions"][i][j]
    n_diff = sum(cells[key]["n"] for key in CELLS[1:3])
    changes_diff = sum(cells[key]["spike_changes"] for key in CELLS[1:3])
    for pooled in cells.values():
        pooled["abs_delta_u_mean"] = pooled["abs_delta_u_sum"] / pooled["n"]
        pooled["baseline_threshold_margin_mean"] = pooled["baseline_threshold_margin_sum"] / pooled["n"]
        pooled["spike_change_fraction"] = pooled["spike_changes"] / pooled["n"]
    return {"fixed_state": {"positions_with_successors": expected_all, "discordant_fired_positions": n_diff,
                           "spike_changes": changes_diff, "fraction_over_discordant": changes_diff / n_diff,
                           "fraction_over_successor_positions": changes_diff / expected_all,
                           "mean_abs_beta_plus_minus_across_channels_and_seeds": mean(beta_gap),
                           "cells": cells},
            "closed_loop": {"samples_pooled_across_seeds": validated, "prediction_flips": flips,
                            "prediction_flip_fraction": flips / validated, "baseline_correct": original_correct,
                            "swapped_correct": swapped_correct, "swapped_minus_baseline_pp_by_seed": closed_pp,
                            "swapped_minus_baseline_mean_pp": mean(closed_pp),
                            "pooled_score_margin_means": {name: {stat: value / validated for stat, value in values.items()}
                                                          for name, values in margins.items()}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=Path("results/shd-b5"))
    out = parser.parse_args().out
    formal = read(out / "formal-complete.json")
    print(json.dumps({gate: replay_summary(out, formal, gate) for gate in ("spike_sign", "residual_sign")},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
