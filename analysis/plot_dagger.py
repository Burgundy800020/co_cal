"""Plot a DAgger run: eval return vs env steps and vs online terminations (expert reference + convergence
point), cumulative terminations, and the imitation losses.

Usage: python analysis/plot_dagger.py <run_dir> [out_dir] [ema_alpha]   (defaults: results/figures, 0.05)
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from safe_f2o.dagger import convergence_point
from safe_f2o.logging_utils import read_jsonl
from safe_f2o.config import load_config
from plot_online import ema


def main(run_dir, out=os.path.join("results", "figures"), ema_alpha=0.05):
    ema_alpha = float(ema_alpha)
    log = read_jsonl(os.path.join(run_dir, "train_log.jsonl"))
    ev = [r for r in log if r["kind"] == "eval"]
    ep = [r for r in log if r["kind"] == "episode"]
    rd = [r for r in log if r["kind"] == "round"]
    ex = next(r for r in log if r["kind"] == "expert_eval")
    patience = load_config(os.path.join(run_dir, "config.yaml"))["dagger"].get("converge_patience", 1)
    conv = convergence_point(ev, ex["target"], patience)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, x in ((axes[0, 0], "step"), (axes[0, 1], "n_terminations")):
        m = np.array([r["mean_return"] for r in ev])
        s = np.array([r["std_return"] for r in ev])
        xs = [r[x] for r in ev]
        ax.plot(xs, m, marker="o", ms=3, label="eval mean")
        ax.fill_between(xs, m - s, m + s, alpha=0.2, label="eval ±1 std")
        if ep:
            ax.scatter([r[x] for r in ep], [r["ret"] for r in ep], s=2, c="0.6", label="train episode")
            ax.plot([r[x] for r in ep], ema([r["ret"] for r in ep], ema_alpha), color="C3",
                    label=f"train EMA (α={ema_alpha})")
        ax.axhline(ex["mean_return"], color="k", lw=1, label="expert")
        ax.axhline(ex["target"], color="k", lw=1, ls=":", label="convergence target")
        if conv is not None:
            ax.axvline(conv[x], color="C2", ls="--", lw=1,
                       label=f"converged: {conv[x]} {'steps' if x == 'step' else 'terminations'}")
        ax.set_xlabel("env steps" if x == "step" else "online terminations")
        ax.set_ylabel("return")
        ax.legend(fontsize=7)

    ax = axes[1, 0]
    ax.plot([0] + [r["step"] for r in ep], [0] + [r["n_terminations"] for r in ep], color="C0",
            label="terminations (total)")
    if any(r["n_terminations_expert"] for r in ep):
        ax.plot([r["step"] for r in ep], [r["n_terminations_expert"] for r in ep], color="C3", ls="--",
                label="under expert control")
    ax.set_xlabel("env steps"); ax.set_ylabel("cumulative terminations")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    st = [r["step"] for r in rd]
    ax.plot(st, [r["label_mse"] for r in rd], color="C1", label="on-policy MSE(π, π*) before BC")
    ax.plot(st, [r["bc_loss_last"] for r in rd], color="C4", label="BC loss on aggregate (end of round)")
    ax.set_yscale("log")
    ax.set_xlabel("env steps"); ax.set_ylabel("action MSE (log)")
    ax.legend(fontsize=8)
    for a in axes.flat:
        a.grid(alpha=0.3)
    plt.tight_layout()
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, os.path.basename(os.path.normpath(run_dir)) + "_dagger.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main(*sys.argv[1:4])
