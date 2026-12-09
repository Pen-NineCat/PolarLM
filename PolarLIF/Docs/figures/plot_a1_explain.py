"""Draw the "how to read A1" figure from the frozen primary configuration.

Everything here is computed from the same generator call and the same readout the
registered A1 run used (``generate_episodes`` + ``recall_batched``), so the four
panels describe exactly the cells reported in Docs/Results/A1_快权重结果.md:

  A. squared error split into a class-common pedestal and class-specific
     fluctuation.  argmax is invariant to the pedestal.
  B. Top-1 on untouched keys by write position: the delta rule leaves a key
     written early exposed to every later write; the add rule is nearly flat.
  C. the registered interaction, taken apart by term.  The negative value sits
     almost entirely in the argmax-neutral pedestal term.
  D. margin distribution of the two delta cells on untouched keys.

Panels A, B and D and the Top-1 interaction in C are post-hoc; only the
squared-error interaction in C is the pre-registered statistic.

Run: uv run --locked --offline python Docs/figures/plot_a1_explain.py
"""

import argparse
import sys
from pathlib import Path

# Allow direct execution as the README does: uv run --locked --offline python Docs/figures/<name>
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ptc_lif.fast_weights_a1 import D_VALUE, EPISODES, generate_episodes
from ptc_lif.fast_weights_batch import recall_batched

N_KEYS, BATCH, RESAMPLES = 32, 128, 5000
COLORS = {"binary": "#0072B2", "ternary": "#D55E00", "unsigned": "#009E73"}
CELLS = [("binary", "add"), ("binary", "delta"), ("ternary", "add"),
         ("ternary", "delta"), ("unsigned", "add"), ("unsigned", "delta")]


def collect():
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    labels = torch.eye(D_VALUE, dtype=torch.float64)
    episodes = generate_episodes(N_KEYS, True, EPISODES)
    targets = episodes.targets
    onehot = np.zeros((EPISODES, N_KEYS, D_VALUE))
    np.put_along_axis(onehot, targets[..., None], 1.0, axis=-1)
    cells = {}
    for encoding, rule in CELLS:
        read = np.empty((EPISODES, N_KEYS, D_VALUE))
        for start in range(0, EPISODES, BATCH):
            span = slice(start, start + BATCH)
            keys = torch.from_numpy(episodes.keys[span])
            rows = torch.arange(len(keys))
            write_keys = keys[rows[:, None], episodes.write_ids[span]]
            write_values = labels[episodes.write_labels[span]]
            read[span] = recall_batched(write_keys, write_values, keys,
                                        encoding=encoding, rule=rule).numpy()
        maxima = read.max(-1, keepdims=True)
        deviation = read - onehot
        pedestal = deviation.mean(-1)
        cells[(encoding, rule)] = {
            "pedestal": 16 * pedestal**2,
            "fluct": ((deviation - pedestal[..., None]) ** 2).sum(-1),
            "correct": (np.argmax(read >= maxima - 1e-12, axis=-1) == targets).astype(float),
            "margin": np.take_along_axis(read, targets[..., None], -1)[..., 0]
                      - np.where(np.arange(D_VALUE) == targets[..., None], -np.inf, read).max(-1),
        }
    return episodes, cells


def intervals(diffs):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([2027, 32, 77])))
    ids = rng.integers(len(diffs), size=(RESAMPLES, len(diffs)))
    means = diffs[ids].mean(1)
    return diffs.mean(), np.quantile(means, 0.025), np.quantile(means, 0.975)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("a1_explain.png"))
    args = parser.parse_args()
    episodes, cells = collect()
    rewritten = episodes.rewritten
    untouched = ~rewritten

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.0))

    # A · where the squared error lives
    axis = axes[0, 0]
    pedestal = np.array([cells[c]["pedestal"].mean() for c in CELLS])
    fluct = np.array([cells[c]["fluct"].mean() for c in CELLS])
    x = np.arange(len(CELLS))
    axis.bar(x, pedestal, color="#8C8C8C", label="class-common pedestal  $16p^2$")
    axis.bar(x, fluct, bottom=pedestal, color=[COLORS[c[0]] for c in CELLS],
             alpha=0.85, label="class-specific fluctuation  $\\sum_c f_c^2$")
    for xi, (low, high) in enumerate(zip(pedestal, fluct)):
        axis.text(xi, low + high + 0.07, f"{low + high:.2f}", ha="center", va="bottom", fontsize=9)
        if low > 0.15:
            axis.text(xi, low / 2, f"{100 * low / (low + high):.0f}%", ha="center",
                      va="center", fontsize=8.5, color="white")
    axis.set_xticks(x, [f"{e}/{r}" for e, r in CELLS], fontsize=8.5, rotation=18)
    axis.set_ylabel("squared $\\ell_2$ error per query")
    axis.set_ylim(0, 4.7)
    axis.set_title("A · under `add` a large part of the error is a\nclass-common offset that argmax ignores",
                   loc="left", fontsize=10.5)
    axis.legend(fontsize=8.3, frameon=False, loc="upper left")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.22)

    # B · recency
    axis = axes[0, 1]
    edges = [0, 8, 16, 24, 32]
    mid = [4, 12, 20, 28]
    for encoding in ("binary", "ternary"):
        for rule, style, marker in (("add", "--", "s"), ("delta", "-", "o")):
            correct = cells[(encoding, rule)]["correct"][:, :, None]
            means, errors = [], []
            for low, high in zip(edges[:-1], edges[1:]):
                mask = untouched[:, low:high, None]
                count = mask.sum((1, 2))
                usable = count > 0
                per_episode = (correct[:, low:high] * mask).sum((1, 2))[usable] / count[usable]
                means.append(100 * per_episode.mean())
                errors.append(100 * per_episode.std(ddof=1) / np.sqrt(len(per_episode)))
            axis.errorbar(mid, means, yerr=errors, linestyle=style, marker=marker,
                          color=COLORS[encoding], markersize=5, linewidth=1.6, capsize=3,
                          label=f"{encoding}/{rule}")
    axis.set_xticks(mid, [f"{low}-{high - 1}" for low, high in zip(edges[:-1], edges[1:])])
    axis.set_xlabel("write position (0 = written first), binned by 8")
    axis.set_ylabel("Top-1 on untouched keys")
    axis.set_ylim(80, 101)
    axis.set_title("B · under `delta` a key written early keeps the\ninterference of every later write",
                   loc="left", fontsize=10.5)
    axis.legend(fontsize=8.3, frameon=False, loc="lower right", ncol=2)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.22)

    # C · interaction by term
    axis = axes[1, 0]
    gains = {}
    for term in ("pedestal", "fluct"):
        for encoding in ("binary", "ternary"):
            gains[(term, encoding)] = (cells[(encoding, "add")][term]
                                       - cells[(encoding, "delta")][term]).mean(-1)
    gains[("total", "binary")] = gains[("pedestal", "binary")] + gains[("fluct", "binary")]
    gains[("total", "ternary")] = gains[("pedestal", "ternary")] + gains[("fluct", "ternary")]
    rows = [("pedestal", "$16p^2$  (argmax-neutral)"), ("fluct", "$\\sum_c f_c^2$  (decides argmax)"),
            ("total", "total (pre-registered)")]
    values, lows, highs = [], [], []
    for term, _ in rows:
        mean, low, high = intervals(gains[(term, "ternary")] - gains[(term, "binary")])
        values.append(mean), lows.append(low), highs.append(high)
    y = np.arange(len(rows))
    axis.barh(y, values, color=["#8C8C8C", COLORS["ternary"], "#444444"])
    axis.errorbar(values, y, xerr=[np.array(values) - lows, np.array(highs) - values],
                  fmt="none", ecolor="black", capsize=4, linewidth=1.2)
    for yi, value in zip(y, values):
        axis.text(value - 0.025, yi + 0.19, f"{value:+.3f}", fontsize=9, ha="right")
    axis.axvline(0, color="black", linewidth=0.9)
    axis.set_yticks(y, [label for _, label in rows], fontsize=9)
    axis.set_xlim(-0.9, 0.1)
    axis.set_xlabel("interaction  $\\Delta_{\\mathrm{ternary}}-\\Delta_{\\mathrm{binary}}$  "
                    "(negative = `delta` helps binary more)")
    axis.set_title("C · the negative interaction is almost entirely in the\nterm that cannot change the answer",
                   loc="left", fontsize=10.5)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x", alpha=0.22)

    # D · margins of the two delta cells
    axis = axes[1, 1]
    for encoding in ("binary", "ternary"):
        margin = cells[(encoding, "delta")]["margin"][untouched]
        axis.hist(np.clip(margin, -1.0, 1.5), bins=90, density=True, histtype="step",
                  linewidth=1.6, color=COLORS[encoding],
                  label=f"{encoding}/delta  ({100 * (margin < 0).mean():.1f}% below 0)")
    axis.axvline(0, color="black", linewidth=0.9)
    axis.set_yscale("log")
    axis.set_xlabel("margin = true-class score $-$ best competitor (untouched keys)")
    axis.set_ylabel("density (log)")
    axis.set_title("D · at nearly equal mean error the binary keys sit\ncloser to the decision boundary",
                   loc="left", fontsize=10.5)
    axis.legend(fontsize=8.5, frameon=False)
    axis.spines[["top", "right"]].set_visible(False)

    fig.suptitle("A1 · reading the 32-key fast-weight result", x=0.012, ha="left",
                 fontweight="bold", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(args.output, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"wrote {args.output}")

    # numbers quoted in the write-up
    print("pedestal share of squared error, all keys:")
    for cell in CELLS:
        total = cells[cell]["pedestal"].mean() + cells[cell]["fluct"].mean()
        print(f"  {cell[0]:8s}/{cell[1]:5s} {100 * cells[cell]['pedestal'].mean() / total:5.1f}%"
              f"   total {total:.4f}")
    for encoding in ("binary", "ternary"):
        correct = cells[(encoding, "delta")]["correct"]
        margin = cells[(encoding, "delta")]["margin"][untouched]
        print(f"  {encoding}/delta untouched: Top-1 {100 * correct[untouched].mean():.2f}%  "
              f"margin {margin.mean():+.3f}  below0 {100 * (margin < 0).mean():.2f}%")


if __name__ == "__main__":
    main()
