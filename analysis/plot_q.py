"""Plot the critic's Q-value over training steps for one run.

Q = critic's Q(s, a) on the training batch (buffer actions; half offline, half online data). The log
stores per-window means of Q1 and Q2 (1000-step windows); plotted here as their average.

Usage: python analysis/plot_q.py <run_dir> [out_png]   (out_png default: <run_dir>/figures/q_value.png)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from safe_f2o.logging_utils import read_jsonl

SERIES = "#257de0"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def main(run_dir, out=None):
    tr = [r for r in read_jsonl(os.path.join(run_dir, "train_log.jsonl")) if r["kind"] == "train" and "q1" in r]
    steps = [r["step"] / 1000 for r in tr]
    q = [(r["q1"] + r["q2"]) / 2 for r in tr]

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(steps, q, color=SERIES, lw=2, solid_capstyle="round")
    ax.set_xlabel("environment steps (thousands)")
    ax.set_ylabel("Q-value")
    ax.set_title("Critic Q-value during online fine-tuning", loc="left", fontsize=11, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(length=0)
    ax.set_xlim(0, max(steps))
    fig.tight_layout()

    out = out or os.path.join(run_dir, "figures", "q_value.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
