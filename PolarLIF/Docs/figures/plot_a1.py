"""Draw the A1 load curves directly from the machine-readable experiment output."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--summary", type=Path, default=root / "results/fast-weights-a1/summary.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("a1_load.png"))
    args = parser.parse_args()
    report = json.loads(args.summary.read_text(encoding="utf-8"))
    loads = report["protocol"]["loads"]
    scenarios = report["scenarios"]
    colors = {"binary": "#0072B2", "ternary": "#D55E00", "unsigned": "#009E73"}
    styles = {"add": ("--", "o"), "delta": ("-", "s")}
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0), sharex=True, sharey="row")
    for col, (suffix, title) in enumerate((("once", "Write each key once"),
                                          ("overwrite", "Rewrite half the keys"))):
        axes[0, col].set_title(title, loc="left", pad=11, fontweight="bold")
        for row, metric in enumerate(("squared_l2", "top1")):
            axis = axes[row, col]
            for encoding in report["protocol"]["encodings"]:
                for rule in report["protocol"]["rules"]:
                    cell = f"{encoding}/{rule}"
                    points = [scenarios[f"n{n}_{suffix}"]["cells"][cell]["recall"]["all"][metric] for n in loads]
                    line, marker = styles[rule]
                    axis.plot(loads, points, label=cell, color=colors[encoding],
                              linestyle=line, marker=marker, markersize=4.5)
            axis.set_xscale("log", base=2)
            axis.set_xticks(loads, labels=[str(n) for n in loads])
            axis.grid(axis="y", alpha=0.24)
            axis.spines[["top", "right"]].set_visible(False)
            if row == 0:
                axis.set_yscale("log")
            else:
                axis.set_ylim(0.3, 1.02)
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
                axis.set_xlabel("Number of logical keys")
    axes[0, 0].set_ylabel("Mean squared L2 error (log scale)")
    axes[1, 0].set_ylabel("Top-1 accuracy")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle("A1 · Fast-weight recall under load", x=0.09, ha="left", fontweight="bold", fontsize=15)
    fig.tight_layout(rect=(0.035, 0.12, 0.98, 0.94))
    fig.savefig(args.output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
