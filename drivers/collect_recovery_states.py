"""Roll out learner checkpoints and save the simulator states before each termination.

These are the states a recovery expert is trained from (`recovery:` block in a train_online config).
The learner acts with Gaussian exploration noise, as in online fine-tuning, so the states match what the
expert would be handed during training.

Output npz (one row per state): qpos, qvel, obs, steps_to_term, t, episode, source (index into
`sources` in the side-car json), + summary json with per-source termination stats.

Usage: python drivers/collect_recovery_states.py results/td3bc_ant_medium [more run dirs ...]
           [--episodes 200] [--lookback 50] [--noise 0.1] [--out runs/recovery_states/ant_medium.npz]
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from safe_f2o.checkpoint import load_agent, load_run_config
from safe_f2o.data import make_env
from safe_f2o.logging_utils import write_json
from safe_f2o.recovery import collect_pre_termination_states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("learners", nargs="+", help="run dirs (config.yaml + model.pt) of learner policies")
    ap.add_argument("--episodes", type=int, default=200, help="episodes per learner")
    ap.add_argument("--lookback", type=int, default=50, help="states kept before each termination")
    ap.add_argument("--noise", type=float, default=0.1, help="exploration noise (fraction of max action)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join("runs", "recovery_states", "states.npz"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    parts, summary = [], {"sources": args.learners, "args": vars(args), "per_source": []}
    dataset = None
    for si, rd in enumerate(args.learners):
        ds = load_run_config(rd)["dataset"]
        assert dataset in (None, ds), f"learners from different datasets: {dataset} vs {ds}"
        dataset = ds
        env = make_env(ds)
        agent, norm, _ = load_agent(rd, env, load_optim=False)
        d = collect_pre_termination_states(env, lambda o: agent.act(norm(o)), args.episodes,
                                           lookback=args.lookback, expl_noise=args.noise,
                                           seed=args.seed + 100_000 * si)
        d["source"] = np.full(len(d["steps_to_term"]), si)
        parts.append(d)
        st = dict(source=rd, episodes=args.episodes, terminated=int(d["ep_terminated"].sum()),
                  median_length=float(np.median(d["ep_length"])), states=int(len(d["steps_to_term"])))
        summary["per_source"].append(st)
        print(f"{rd}: {st['terminated']}/{args.episodes} episodes terminated "
              f"(median length {st['median_length']:.0f}) -> {st['states']} states", flush=True)
        env.close()

    keys = ("qpos", "qvel", "obs", "steps_to_term", "t", "episode", "source")
    np.savez_compressed(args.out, **{k: np.concatenate([p[k] for p in parts]) for k in keys})
    summary["dataset"] = dataset
    write_json(os.path.splitext(args.out)[0] + ".json", summary)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
