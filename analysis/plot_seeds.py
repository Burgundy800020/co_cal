"""Aggregate an online experiment over seeds: mean ± 1 std across seeds (not across eval episodes).

Panels: (1) eval return vs env steps, (2) eval return vs online terminations,
(3) cumulative terminations vs env steps.
Return-vs-terminations: each seed reaches a given termination count at a different step, so each seed's
eval-return curve is linearly interpolated onto a common termination grid, up to the smallest final
count across seeds (so every grid point averages all seeds).

Several experiments are overlaid in one figure (one colour each, legend = --labels, default the exp dir name).

Usage: python analysis/plot_seeds.py <exp_dir with seed*/ run dirs> [<exp_dir> ...] [--labels L1 L2 ...] [--out results/figures]
  one exp  -> <out>/<exp>_seeds.png
  several  -> <out>/<exp1>_vs_<exp2>....png
"""
import argparse
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from safe_f2o.logging_utils import read_jsonl

COLORS = ["#d95f02", "#2a6fdb", "#1b9e77", "#7570b3", "#e7298a"]  # one per experiment, in argument order


def load_seed(run_dir):
    log = read_jsonl(os.path.join(run_dir, "train_log.jsonl"))
    ev = [r for r in log if r["kind"] == "eval"]
    ep = [r for r in log if r["kind"] == "episode"]
    return {
        "eval_step": np.array([r["step"] for r in ev]),
        "eval_term": np.array([r["n_terminations"] for r in ev], dtype=float),
        "eval_ret": np.array([r["mean_return"] for r in ev]),
        # cumulative terminations as a step function of env steps (starts at 0)
        "ep_step": np.array([0] + [r["step"] for r in ep]),
        "ep_term": np.array([0] + [r["n_terminations"] for r in ep], dtype=float),
    }


def band(ax, x, ys, color, label):
    m, s = ys.mean(0), ys.std(0)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.2, lw=0)
    ax.plot(x, m, color=color, lw=2, label=label)


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(alpha=0.25)
    if xlabel == "env steps":
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_exp(axes, exp_dir, color, name=None):
    runs = sorted(d for d in glob.glob(os.path.join(exp_dir, "seed*")) if os.path.isdir(d))
    assert runs, f"no seed*/ run dirs in {exp_dir}"
    seeds = [load_seed(d) for d in runs]
    n = len(seeds)
    label = f"{name or os.path.basename(os.path.normpath(exp_dir))} ({n} seeds)"

    # 1) eval return vs env steps (all seeds share eval steps)
    steps = seeds[0]["eval_step"]
    assert all(np.array_equal(s["eval_step"], steps) for s in seeds), f"{exp_dir}: seeds have different eval steps"
    band(axes[0], steps, np.stack([s["eval_ret"] for s in seeds]), color, label)

    # 2) eval return vs terminations (interpolated onto a common grid, up to this exp's smallest final count)
    t_max = min(s["eval_term"][-1] for s in seeds)
    grid = np.linspace(0, t_max, 200)
    ys = []
    for s in seeds:
        t, idx = np.unique(s["eval_term"], return_index=True)  # np.interp needs increasing x
        ys.append(np.interp(grid, t, s["eval_ret"][idx]))
    band(axes[1], grid, np.stack(ys), color, label)

    # 3) cumulative terminations vs env steps
    total = max(s["ep_step"][-1] for s in seeds)
    sgrid = np.linspace(0, total, 400)
    ys = [s["ep_term"][np.searchsorted(s["ep_step"], sgrid, side="right") - 1] for s in seeds]
    band(axes[2], sgrid, np.stack(ys), color, label)


def main(exp_dirs, out=os.path.join("results", "figures"), labels=None):
    names = [os.path.basename(os.path.normpath(d)) for d in exp_dirs]
    labels = labels or names
    assert len(labels) == len(exp_dirs), "need one label per exp dir"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for d, color, lab in zip(exp_dirs, COLORS, labels):
        plot_exp(axes, d, color, lab)
    style(axes[0], "env steps", "eval return", "Eval return vs env steps (mean ± 1 std over seeds)")
    style(axes[1], "online terminations", "eval return", "Eval return vs online terminations")
    style(axes[2], "env steps", "cumulative terminations", "Online terminations vs env steps")
    if len(exp_dirs) > 1:
        axes[0].legend(fontsize=8, loc="lower right", frameon=False)
    fig.suptitle(" vs ".join(labels), x=0.01, ha="left", fontsize=11)
    plt.tight_layout()
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, (f"{names[0]}_seeds" if len(names) == 1 else "_vs_".join(names)) + ".png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dirs", nargs="+")
    ap.add_argument("--labels", nargs="+", help="legend name per exp dir (default: dir name)")
    ap.add_argument("--out", default=os.path.join("results", "figures"))
    a = ap.parse_args()
    main(a.exp_dirs, a.out, a.labels)
