"""Recovery start states: simulator states the learner visited shortly before it terminated.

Used to train an expert that is good at taking over from the learner: online RL episodes are started
(with some probability) from these states instead of the env's initial state distribution, and a
policy's recovery ability is measured as the fraction of held-out pre-termination states from which it
survives the next `horizon` steps.

MuJoCo envs only (state = qpos, qvel). Restoring reproduces the trajectory exactly (Ant-v5: <1e-10
over 50 steps). The first obs is returned from storage: Gymnasium's contact-force obs entries lag the
state by one physics step, so recomputing them at the restored state can differ.
"""
import mujoco
import numpy as np


def sim_state(env):
    u = env.unwrapped
    return u.data.qpos.copy(), u.data.qvel.copy()


def restore(env, qpos, qvel, seed=None, obs=None):
    """Start a fresh episode (time-limit counter reset) from the given simulator state. Returns `obs`
    (the obs recorded with this state) if given, else the obs recomputed at the restored state."""
    env.reset(seed=seed)
    u = env.unwrapped
    u.set_state(qpos, qvel)
    if obs is not None:
        return np.array(obs, copy=True)
    mujoco.mj_rnePostConstraint(u.model, u.data)  # contact forces (cfrc_ext) in case the obs uses them
    return u._get_obs()


def collect_pre_termination_states(env, act_fn, n_episodes, lookback=50, expl_noise=0.1, seed=0):
    """Roll out `act_fn(raw_obs) -> action` (+ Gaussian exploration noise, as in online training) for
    `n_episodes`; for every terminated episode keep the simulator states of its last `lookback` steps.

    Returns dict of arrays (one row per kept state): qpos, qvel, obs (raw), steps_to_term (1 = the state
    from which the terminating step was taken), t (step index in the episode), episode (index); plus
    per-episode `ep_length` and `ep_terminated`.
    """
    rng = np.random.default_rng(seed)
    max_action = float(env.action_space.high[0])
    act_dim = env.action_space.shape[0]
    out = {k: [] for k in ("qpos", "qvel", "obs", "steps_to_term", "t", "episode")}
    ep_length, ep_terminated = [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        traj, done, term = [], False, False
        while not done:
            qpos, qvel = sim_state(env)
            traj.append((qpos, qvel, obs))
            a = act_fn(obs) + rng.normal(0.0, expl_noise * max_action, size=act_dim)
            obs, _, term, trunc, _ = env.step(np.clip(a, -max_action, max_action).astype(np.float32))
            done = term or trunc
        n = len(traj)
        ep_length.append(n)
        ep_terminated.append(bool(term))
        if term:
            for t in range(max(0, n - lookback), n):
                qpos, qvel, o = traj[t]
                out["qpos"].append(qpos); out["qvel"].append(qvel); out["obs"].append(o)
                out["steps_to_term"].append(n - t); out["t"].append(t); out["episode"].append(ep)
    res = {k: np.asarray(v) for k, v in out.items()}
    res.update(ep_length=np.asarray(ep_length), ep_terminated=np.asarray(ep_terminated))
    return res


class RecoveryStarts:
    """Pre-termination states as episode starts (training) and as a recovery benchmark (eval).

    States are filtered to `lead[0] <= steps_to_term <= lead[1]` and `t >= min_t`, then split into
    train / eval by learner episode (states within an episode are strongly correlated).
    """

    def __init__(self, path, lead=(5, 50), min_t=0, eval_frac=0.2, seed=0):
        d = np.load(path)
        keep = (d["steps_to_term"] >= lead[0]) & (d["steps_to_term"] <= lead[1]) & (d["t"] >= min_t)
        self.qpos, self.qvel, self.obs = d["qpos"][keep], d["qvel"][keep], d["obs"][keep]
        self.steps_to_term = d["steps_to_term"][keep]
        ep_key = d["source"][keep] * 1_000_000 + d["episode"][keep] if "source" in d else d["episode"][keep]
        eps = np.unique(ep_key)
        rng = np.random.default_rng(seed)
        eval_eps = rng.choice(eps, int(round(eval_frac * len(eps))), replace=False)
        is_eval = np.isin(ep_key, eval_eps)
        self.train_idx, self.eval_idx = np.flatnonzero(~is_eval), np.flatnonzero(is_eval)
        if len(self.train_idx) == 0:
            raise ValueError(f"no recovery states left after filtering {path}")
        self.n_episodes = dict(train=len(eps) - len(eval_eps), eval=len(eval_eps))

    def reset_fn(self, prob):
        """`reset_fn(env, rng) -> obs` for `run_online`: recovery start with probability `prob`."""
        def reset(env, rng):
            if rng.random() < prob:
                i = self.train_idx[rng.integers(len(self.train_idx))]
                return restore(env, self.qpos[i], self.qvel[i], seed=int(rng.integers(2**31)), obs=self.obs[i])
            return env.reset(seed=int(rng.integers(2**31)))[0]
        return reset

    def evaluate(self, env, act_fn, n_states=200, horizon=100, seed=0):
        """Deterministic `act_fn(raw_obs)` from up to `n_states` held-out states (evenly spaced, fixed
        across calls); survival = no termination within `horizon` steps."""
        idx = self.eval_idx
        if len(idx) == 0:
            return {}
        idx = idx[np.linspace(0, len(idx) - 1, min(n_states, len(idx))).astype(int)]
        survived, rets = [], []
        for j, i in enumerate(idx):
            obs = restore(env, self.qpos[i], self.qvel[i], seed=seed + j, obs=self.obs[i])
            ret, term = 0.0, False
            for _ in range(horizon):
                obs, r, term, trunc, _ = env.step(act_fn(obs))
                ret += r
                if term or trunc:
                    break
            survived.append(not term)
            rets.append(ret)
        survived = np.asarray(survived)
        lead = self.steps_to_term[idx]
        out = dict(recovery_survival=float(survived.mean()), recovery_return=float(np.mean(rets)),
                   recovery_n=int(len(idx)))
        for name, lo, hi in (("1_10", 1, 10), ("11_25", 11, 25), ("26plus", 26, np.inf)):
            m = (lead >= lo) & (lead <= hi)  # by how close to the learner's fall the state was
            if m.any():
                out[f"recovery_survival_lead{name}"] = float(survived[m].mean())
        return out
