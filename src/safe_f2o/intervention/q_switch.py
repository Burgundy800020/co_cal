"""Q-level expert switch with an episode-based, re-scored conformal threshold (notes/switch_signal.md).

Score:     s(o) = min(Q1, Q2)(o, pi(o)) of the *learner* (deterministic action, normalised obs).
Decision points: learner-controlled steps past the episode burn-in (incl. the step an alarm fires).
Window:    the last `episodes` (E) completed episodes; from each, `steps_per_episode` (H) of its
           decision points sampled uniformly at random (reservoir sampling; all if it has fewer).
Threshold: tau = lower alpha-quantile (weighted, finite-sample corrected) of the window's scores,
           re-scored with the current critic/policy at the start of each episode (whenever the window
           changes). Each point of episode i has weight n_i / k_i (decision points / points sampled),
           so the window represents the step distribution: a short episode no longer counts as much
           as a long one.
Decision:  at a decision point, the expert takes over for `takeover_steps` steps if s(o) < tau.
alpha:     annealed linearly from `alpha_start` to `alpha_end` over `alpha_anneal_steps` env steps
           (more interventions early, when the policy fails most); applied at each re-score.
No alarms until the window holds E episodes.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from .conformal_threshold import weighted_conformal_quantile


@torch.no_grad()
def q_score(agent, obs):
    """min(Q1, Q2)(o, pi(o)) for a batch (N, obs_dim) or a single obs; returns np array / float."""
    o = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=agent.device)
    single = o.ndim == 1
    if single:
        o = o.unsqueeze(0)
    q1, q2 = agent.critic(o, agent.actor(o))
    s = torch.min(q1, q2).cpu().numpy()
    return float(s[0]) if single else s


@dataclass
class QSwitchConfig:
    alpha_start: float = 0.01      # target alarm rate per decision point at step 0 ...
    alpha_end: float = 0.01        # ... annealed linearly to this ...
    alpha_anneal_steps: int = 0    # ... over this many env steps (0 -> alpha_end from the start)
    episodes: int = 10             # E: completed episodes in the calibration window
    steps_per_episode: int = 100   # H: decision points sampled (uniformly) from each episode
    burn_in: int = 25              # m: first steps of each episode are not decision points (learner acts)
    takeover_steps: int = 10       # k: expert steps per takeover

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        if "alpha" in d:  # constant alpha (older configs)
            assert "alpha_start" not in d and "alpha_end" not in d, "give alpha or alpha_start/alpha_end"
            d["alpha_start"] = d["alpha_end"] = d.pop("alpha")
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def alpha_at(self, step):
        if step >= self.alpha_anneal_steps:
            return self.alpha_end
        return self.alpha_start + step / self.alpha_anneal_steps * (self.alpha_end - self.alpha_start)


class QSwitch:
    def __init__(self, cfg: QSwitchConfig, obs_dim, seed=0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.cur = np.zeros((cfg.steps_per_episode, obs_dim), dtype=np.float32)  # current episode's reservoir
        self.cur_n = 0                                  # decision points seen in the current episode
        self.window = deque(maxlen=cfg.episodes)        # per completed episode: (obs (k_i, obs_dim), n_i)
        self.tau = None                                 # None -> window not full yet, no alarms
        self.expert_left = 0                            # remaining steps of the current takeover
        self.window_changed = False                     # set at episode end -> re-score on the next step
        self.win_scores = self.win_weights = None
        # cumulative counters (logged)
        self.n_decisions = self.n_alarms = self.n_expert_steps = self.n_steps = 0
        self.last_score = float("nan")

    @property
    def alpha(self):
        """Current target alarm rate (n_steps = env steps so far)."""
        return self.cfg.alpha_at(self.n_steps)

    @property
    def full(self):
        return len(self.window) == self.cfg.episodes

    def reset_episode(self):
        """End of episode: commit its sampled decision points (+ its decision-point count n_i) to the
        window; end any takeover."""
        self.window.append((self.cur[: min(self.cur_n, self.cfg.steps_per_episode)].copy(), self.cur_n))
        self.cur_n = 0
        self.expert_left = 0
        self.window_changed = True

    def decide(self, agent, obs, t_in_episode):
        """Called once per env step with the normalised obs. Returns True if the expert acts."""
        self.n_steps += 1
        if self.window_changed and self.full:
            self.rescore(agent)

        if self.expert_left > 0:
            self.expert_left -= 1
            self.n_expert_steps += 1
            return True
        if t_in_episode < self.cfg.burn_in:
            return False

        # decision point
        self.n_decisions += 1
        s = q_score(agent, obs)
        self.last_score = s
        self._sample(obs)
        if self.tau is not None and s < self.tau:
            self.n_alarms += 1
            self.n_expert_steps += 1
            self.expert_left = self.cfg.takeover_steps - 1
            return True
        return False

    def rescore(self, agent):
        """Re-score the window with the current critic/policy and recompute tau."""
        pts, wts = self.window_data()
        if len(pts) == 0:  # e.g. every episode in the window ended inside the burn-in
            self.tau, self.win_scores, self.win_weights = None, None, None
        else:
            self.win_scores, self.win_weights = q_score(agent, pts), wts
            # alarm iff s < tau  <=>  nonconformity -s exceeds its weighted (1 - alpha) quantile
            self.tau = -weighted_conformal_quantile(-self.win_scores, wts, self.alpha)
        self.window_changed = False

    def window_data(self):
        """All window points (N, obs_dim) and their weights n_i / k_i (N,)."""
        eps = [(o, n) for o, n in self.window if len(o)]
        if not eps:
            return np.zeros((0, self.cur.shape[1]), np.float32), np.zeros(0)
        return (np.concatenate([o for o, _ in eps]),
                np.concatenate([np.full(len(o), n / len(o)) for o, n in eps]))

    def _sample(self, obs):
        """Reservoir sampling: after n decision points, `cur` is a uniform sample of min(n, H) of them."""
        H, i = self.cfg.steps_per_episode, self.cur_n
        if i < H:
            self.cur[i] = obs
        else:
            j = self.rng.integers(i + 1)
            if j < H:
                self.cur[j] = obs
        self.cur_n += 1

    def stats(self):
        """Cumulative switch statistics for the log."""
        out = dict(tau=self.tau, alpha=self.alpha, n_decisions=self.n_decisions, n_alarms=self.n_alarms,
                   n_expert_steps=self.n_expert_steps,
                   alarm_rate=self.n_alarms / max(self.n_decisions, 1),
                   expert_frac=self.n_expert_steps / max(self.n_steps, 1),
                   last_score=self.last_score, window_episodes=len(self.window),
                   window_points=int(sum(len(o) for o, _ in self.window)),
                   window_steps=int(sum(n for _, n in self.window)))
        if self.win_scores is not None:  # step-weighted mean, i.e. over the episodes' decision points
            out.update(win_score_mean=float(np.average(self.win_scores, weights=self.win_weights)),
                       win_score_min=float(self.win_scores.min()))
        return out
