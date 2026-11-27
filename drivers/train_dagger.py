"""DAgger baseline from an offline checkpoint with a frozen expert (src/safe_f2o/dagger.py).

Measures how many env steps / online terminations DAgger needs to reach `converge_frac` x the expert's
eval return. Artefacts -> runs/<name>/<timestamp>/ in the usual run-dir layout; model.pt is the best
eval checkpoint (loadable by `checkpoint.load_agent`).

Usage: python drivers/train_dagger.py configs/dagger_ant_medium.yaml [dagger.total_steps=20000 seed=1 ...]
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
from safe_f2o.checkpoint import load_agent, load_run_config
from safe_f2o.config import load_config
from safe_f2o.dagger import DAggerConfig, run_dagger
from safe_f2o.data import make_env
from safe_f2o.logging_utils import JsonlLogger, make_run_dir, save_config, write_json
from plot_dagger import main as plot_dagger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    ap.add_argument("--runs_root", default="runs")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    dataset = cfg.get("dataset") or load_run_config(cfg["init_from"])["dataset"]
    dcfg = DAggerConfig.from_dict(cfg["dagger"])
    env, eval_env = make_env(dataset), make_env(dataset)

    agent, norm, run_cfg = load_agent(cfg["init_from"], env, cfg["device"], load_optim=False)
    expert, expert_norm, _ = load_agent(cfg["expert_from"], env, cfg["device"], load_optim=False)
    expert_fn = lambda obs: expert.act(expert_norm(obs))  # raw obs; expert uses its own normaliser

    cfg.update(dataset=dataset, algo=run_cfg["algo"], normalize_state=run_cfg.get("normalize_state", False))
    run_dir = make_run_dir(args.runs_root, cfg.get("name") or "dagger_" + dataset.replace("/", "_"))
    save_config(run_dir, cfg)
    norm.save(run_dir)
    print("run dir:", run_dir, "| init:", cfg["init_from"], "| expert:", cfg["expert_from"], "|", dcfg)

    def save(tag):
        agent.actor_target.load_state_dict(agent.actor.state_dict())  # BC trains the actor only
        agent.save(os.path.join(run_dir, "model.pt"))

    log = JsonlLogger(os.path.join(run_dir, "train_log.jsonl"))
    out = run_dagger(agent, env, eval_env, dcfg, expert_fn, norm=norm, logger=log, save_fn=save, seed=cfg["seed"])
    log.close()
    write_json(os.path.join(run_dir, "done.json"), {"steps": dcfg.total_steps, **out})
    c = out["converged_at"]
    print("converged:", "no" if c is None else
          f"step {c['step']} | terminations {c['n_terminations']} | round {c['round']} | return {c['mean_return']:.1f}",
          f"(target {out['target_return']:.1f}) | total terminations {out['n_terminations']}")
    plot_dagger(run_dir, os.path.join(run_dir, "figures"))


if __name__ == "__main__":
    main()
