"""DAgger baseline (Ross et al., 2011): the learner (init from the offline checkpoint) acts, a frozen
expert labels every visited state, and the actor is trained by BC (MSE) on the aggregated labels.

Rounds of `steps_per_round` env steps (episodes continue across rounds, as in online.py):
  1. roll out the mixture policy: per step the expert executes with prob beta_i = beta * beta_decay**i,
     else the learner (deterministic unless expl_noise > 0). Every visited state gets the expert label.
  2. aggregate D <- D u {(s, pi*(s))}
  3. `updates_per_round` BC steps on D (actor only, warm-started; the critic is unused).
  4. every `eval_every_rounds` rounds: evaluate the learner alone.
Cost counters as in online.py: env steps and online terminations (true `terminated`, not truncation),
split by who was in control at the terminal step. Expert labels = every online step (unlimited budget).
"""
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .checkpoint import StateNorm
from .evaluation import evaluate
from .online import default_reset


@dataclass
class DAggerConfig:
    total_steps: int = 100_000
    steps_per_round: int = 2_000        # env steps collected per round
    updates_per_round: int = 1_000      # BC gradient steps on the aggregate after each round
    batch_size: int = 256
    lr: float = 3e-4                    # fresh Adam on the actor
    beta: float = 0.0                   # prob. the expert executes a step in round 0 ...
    beta_decay: float = 1.0             # ... times beta_decay**round (Ross et al.: beta_i = p**i)
    expl_noise: float = 0.0             # Gaussian noise on learner actions (fraction of max_action)
    eval_every_rounds: int = 1
    eval_episodes: int = 10
    expert_eval_episodes: int = 20      # reference return for convergence
    converge_frac: float = 0.9          # converged: eval mean >= converge_frac * expert mean ...
    converge_patience: int = 1          # ... at this many consecutive evals

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def beta_at(self, rnd):
        return self.beta * self.beta_decay ** rnd


class LabelBuffer:
    """Aggregated DAgger dataset: normalised states and their expert labels."""

    def __init__(self, obs_dim, act_dim, max_size, device="cpu"):
        self.obs = np.zeros((max_size, obs_dim), np.float32)
        self.act = np.zeros((max_size, act_dim), np.float32)
        self.size, self.device = 0, torch.device(device)

    def add(self, o, a):
        self.obs[self.size], self.act[self.size] = o, a
        self.size += 1

    def sample(self, n):
        i = np.random.randint(0, self.size, size=n)
        return (torch.as_tensor(self.obs[i], device=self.device),
                torch.as_tensor(self.act[i], device=self.device))


def convergence_point(evals, target, patience=1):
    """First eval row starting a run of `patience` consecutive evals with mean_return >= target, or None."""
    run = 0
    for i, r in enumerate(evals):
        run = run + 1 if r["mean_return"] >= target else 0
        if run >= patience:
            return evals[i - patience + 1]
    return None


def run_dagger(agent, env, eval_env, cfg: DAggerConfig, expert_fn, norm: StateNorm = None, logger=None,
               save_fn=None, seed=0, reset_fn=default_reset):
    """`expert_fn(raw_obs) -> action`; the learner acts on `norm(obs)`. Only `agent.actor` is trained.

    Logs rows with kind in {"expert_eval", "episode", "round", "eval"}, each with `step`, `n_terminations`,
    `n_terminations_expert` and `n_labels`. `save_fn(tag)` is called with "best" on each new best eval.
    Returns a summary dict including the convergence point (step / terminations / round) or None.
    """
    norm = norm or StateNorm()
    rng = np.random.default_rng(seed)
    max_action = float(env.action_space.high[0])
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    log = logger.log if logger is not None else (lambda **kw: None)
    eval_seed = seed + 10_000
    data = LabelBuffer(obs_dim, act_dim, cfg.total_steps, agent.device)
    opt = torch.optim.Adam(agent.actor.parameters(), lr=cfg.lr)

    n_term = n_term_expert = n_expert_steps = n_episodes = 0
    evals, best = [], -np.inf

    def counters():
        return dict(n_terminations=n_term, n_terminations_expert=n_term_expert, n_labels=data.size,
                    n_expert_steps=n_expert_steps)

    ex, _ = evaluate(eval_env, expert_fn, cfg.expert_eval_episodes, seed=eval_seed)
    target = cfg.converge_frac * ex["mean_return"]
    log(kind="expert_eval", step=0, **counters(), **ex, target=target)
    print(f"expert eval {ex['mean_return']:8.1f} +- {ex['std_return']:7.1f} | convergence target {target:.1f}",
          flush=True)

    def do_eval(step, rnd):
        nonlocal best
        res, eps = evaluate(eval_env, agent.act, cfg.eval_episodes, seed=eval_seed, normalize=norm.as_tuple())
        row = dict(kind="eval", step=step, round=rnd, **counters(), **res,
                   mean_length=float(np.mean([e["length"] for e in eps])))
        log(**row)
        evals.append(row)
        print(f"[{step:>7}] round {rnd:>3} eval {res['mean_return']:8.1f} +- {res['std_return']:7.1f} | "
              f"terminations {n_term} (expert {n_term_expert}) | labels {data.size}", flush=True)
        if res["mean_return"] > best:
            best = res["mean_return"]
            if save_fn is not None:
                save_fn("best")

    do_eval(0, 0)
    obs = reset_fn(env, rng)
    ep_ret, ep_len, ep_expert = 0.0, 0, 0
    step, rnd = 0, 0
    n_rounds = -(-cfg.total_steps // cfg.steps_per_round)
    for rnd in range(1, n_rounds + 1):
        t0 = time.time()
        beta = cfg.beta_at(rnd - 1)
        sq_err, n_round = 0.0, 0  # on-policy imitation error: learner vs expert on this round's states
        while n_round < cfg.steps_per_round and step < cfg.total_steps:
            step += 1
            n_round += 1
            o = norm(obs)
            a_exp = np.asarray(expert_fn(obs), dtype=np.float32)
            a_pi = agent.act(o)
            data.add(o, a_exp)
            sq_err += float(np.mean((a_pi - a_exp) ** 2))
            use_expert = rng.random() < beta
            if use_expert:
                a = a_exp
                n_expert_steps += 1
                ep_expert += 1
            else:
                a = a_pi
                if cfg.expl_noise > 0:
                    a = a + rng.normal(0.0, cfg.expl_noise * max_action, size=act_dim)
                a = np.clip(a, -max_action, max_action).astype(np.float32)
            obs, r, term, trunc, _ = env.step(a)
            ep_ret += r
            ep_len += 1
            if term or trunc:
                n_episodes += 1
                n_term += int(term)
                n_term_expert += int(term and use_expert)
                log(kind="episode", step=step, round=rnd, **counters(), episode=n_episodes, ret=float(ep_ret),
                    length=ep_len, terminated=bool(term), expert_steps=ep_expert,
                    terminated_under_expert=bool(term and use_expert))
                obs = reset_fn(env, rng)
                ep_ret, ep_len, ep_expert = 0.0, 0, 0
        t_collect = time.time() - t0

        losses = []
        for _ in range(cfg.updates_per_round):
            o_b, a_b = data.sample(cfg.batch_size)
            loss = F.mse_loss(agent.actor(o_b), a_b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        log(kind="round", step=step, round=rnd, **counters(), beta=beta, label_mse=sq_err / max(n_round, 1),
            bc_loss=float(np.mean(losses)), bc_loss_last=float(np.mean(losses[-50:])),
            t_collect=t_collect, t_train=time.time() - t0 - t_collect)
        if rnd % cfg.eval_every_rounds == 0 or step >= cfg.total_steps:
            do_eval(step, rnd)

    conv = convergence_point(evals, target, cfg.converge_patience)
    out = {**counters(), "n_episodes": n_episodes, "n_rounds": rnd, "expert_return": ex["mean_return"],
           "target_return": target, "best_return": best,
           "converged": conv is not None,
           "converged_at": None if conv is None else {k: conv[k] for k in ("step", "round", "n_terminations",
                                                                          "n_labels", "mean_return")}}
    return out
