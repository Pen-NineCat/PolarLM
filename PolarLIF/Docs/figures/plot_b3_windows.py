"""Plot B3-R's first 20 steps after restoration from the JSON-only summary."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=ROOT / 'results/shd-b3/replay/replay-summary.json')
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('b3_windows.png'))
    args = parser.parse_args()
    data = json.loads(args.summary.read_text(encoding='utf-8'))
    windows = data['metrics']['windows']
    expected = [(20, 34), (63, 77), (106, 120)]
    if [tuple(w['window']) for w in windows] != expected:
        raise ValueError('expected the three registered SHD B3-R windows')
    fig, (spike_ax, voltage_ax) = plt.subplots(1, 2, figsize=(9, 4), sharex=True)
    fig.patch.set_facecolor('#f8fafc')
    for w, color, marker in zip(windows, ('#1669a7', '#a74712', '#217b57'), ('o', 's', '^'), strict=True):
        start, end = w['window']
        followup = w['after_by_step']
        x = [row['steps_after_restoration'] for row in followup]
        if x != list(range(1, 21)) or {row['positions'] for row in followup} != {1_568_000}:
            raise ValueError('unexpected follow-up steps or denominator')
        style = dict(color=color, linewidth=2.0, marker=marker, markevery=[0, 4, 9, 14, 19],
                     markersize=4, label=f'[{start}, {end})')
        spike_ax.plot(x, [row['spike_change_rate'] for row in followup], **style)
        voltage_ax.plot(x, [row['mean_abs_pre_reset_shift'] for row in followup], **style)
    for ax in (spike_ax, voltage_ax):
        ax.set_facecolor('white')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#dbe3ec', linewidth=0.75)
        ax.set_axisbelow(True)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_ylim(bottom=0)
        ax.set_xlabel('Steps after restoring original gate')
    spike_ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    spike_ax.set_title('Ternary spike disagreement', loc='left', pad=10)
    voltage_ax.set_title(r'Mean absolute pre-reset shift $|\Delta U|$', loc='left', pad=10)
    voltage_ax.legend(title='Intervention window', loc='upper right', frameon=False, fontsize=9)
    fig.suptitle('SHD · Voltage and spike effects persist after restoring the gate', x=0.055,
                 y=0.95, ha='left', fontsize=15, fontweight='semibold', color='#14283d')
    fig.text(0.055, 0.055, 'Validation only · 10 checkpoints · 1,568,000 neuron positions per window per step',
             fontsize=9, color='#3b536b')
    fig.subplots_adjust(left=0.075, right=0.97, bottom=0.19, top=0.77, wspace=0.24)
    fig.savefig(args.output, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == '__main__':
    main()
