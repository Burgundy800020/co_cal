"""Film deterministic episodes of saved policies with Q-values overlaid.

Takes run dirs (config.yaml + model.pt [+ state_norm.npz]) or an experiment dir with seed*/ subdirs.
Videos -> <out>/<run label>_ep<k>.mp4 (default out: runs/videos/<experiment name>, git-ignored).

Usage: python drivers/film_q.py results/o2o_ant_medium [--episodes 2] [--out runs/videos/x]
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from safe_f2o.checkpoint import load_agent, load_run_config
from safe_f2o.data import make_env
from safe_f2o.logging_utils import write_json
from safe_f2o.video import compose_frames, large_floor_xml, rollout_with_q, write_video


def run_dirs(paths):
    out = []
    for p in paths:
        seeds = sorted(d for d in glob.glob(os.path.join(p, "seed*")) if os.path.isdir(d))
        out += seeds if seeds else [p]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--episode_seed", type=int, default=1000, help="env seed of the first episode")
    ap.add_argument("--out", default=None)
    ap.add_argument("--size", type=int, default=480)
    args = ap.parse_args()
    out = args.out or os.path.join("runs", "videos", os.path.basename(os.path.normpath(args.paths[0])))
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(1)

    summary = {}
    for rd in run_dirs(args.paths):
        label = os.path.basename(os.path.normpath(rd))
        cfg = load_run_config(rd)
        render_kw = dict(render_mode="rgb_array", width=args.size, height=args.size)
        env = make_env(cfg["dataset"], **render_kw)
        xml = large_floor_xml(env.unwrapped.fullpath, model=env.unwrapped.model) if hasattr(env.unwrapped, "fullpath") else None
        if xml is not None:  # floor big enough to stay visible over a long run (render-only change)
            env.close()
            env = make_env(cfg["dataset"], xml_file=xml, **render_kw)
        agent, norm, _ = load_agent(rd, env, load_optim=False)
        fps = env.metadata.get("render_fps", 30)
        max_steps = env.spec.max_episode_steps or 1000
        for k in range(args.episodes):
            ep = rollout_with_q(env, agent, norm, seed=args.episode_seed + k)
            path = os.path.join(out, f"{label}_ep{k}.mp4")
            title = f"{label}  |  episode seed {args.episode_seed + k}"
            write_video(path, compose_frames(ep, max_steps, title=title), fps)
            q = np.asarray(ep["q1"])
            summary[f"{label}_ep{k}"] = dict(ret=ep["return"], length=ep["length"],
                                            terminated=ep["terminated"], q_min=float(q.min()),
                                            q_max=float(q.max()), q_last=float(q[-1]))
            print(f"{path}: return {ep['return']:7.1f} len {ep['length']:4d} "
                  f"{'TERMINATED' if ep['terminated'] else 'survived'} | Q1 [{q.min():.0f}, {q.max():.0f}]",
                  flush=True)
        env.close()
    write_json(os.path.join(out, "summary.json"), summary)


if __name__ == "__main__":
    main()
