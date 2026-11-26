"""Q-level expert switch with a re-scored sliding-window conformal threshold (notes/switch_signal.md).

Score:     s(o) = min(Q1, Q2)(o, pi(o)) of the *learner* (deterministic action, normalised obs).
Decision:  at every decision point (learner in control, past the episode burn-in) the expert takes
           over for `takeover_steps` steps if s(o) < tau.
Threshold: tau = lower alpha-quantile (finite-sample corrected) of the scores of the last `window`
           decision points, re-scored with the current critic/policy every `rescore_every` env steps.
           The decision point at which an alarm fires is itself added to the window.
No alarms until the window holds `min_calib` points (first calibration).
"""
from dataclasses import dataclass

import numpy as np
import torch

from .conformal_threshold import conformal_quantile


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
    alpha: float = 0.01          # target alarm rate per decision point
    window: int = 10_000         # calibration window W (decision points)
    rescore_every: int = 1000    # N: env steps between re-scoring / threshold updates
    burn_in: int = 25            # m: first steps of each episode are neither alarms nor calibration
    takeover_steps: int = 10     # k: expert steps per takeover
    min_calib: int = 2000        # decision points needed before the first threshold

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


class QSwitch:
    def __init__(self, cfg: QSwitchConfig, obs_dim):
        self.cfg = cfg
        self.win = np.zeros((cfg.window, obs_dim), dtype=np.float32)  # normalised obs ring buffer
        self.win_ptr, self.win_size = 0, 0
        self.tau = None                 # None -> not calibrated yet, no alarms
        self.expert_left = 0            # remaining steps of the current takeover
        self.steps_since_rescore = 0
        # cumulative counters (logged)
        self.n_decisions = self.n_alarms = self.n_expert_steps = self.n_steps = 0
        self.last_score = float("nan")

    def reset_episode(self):
        """Takeovers do not carry over episode boundaries."""
        self.expert_left = 0

    def decide(self, agent, obs, t_in_episode):
        """Called once per env step with the normalised obs. Returns True if the expert acts."""
        self.n_steps += 1
        self.steps_since_rescore += 1
        if self.steps_since_rescore >= self.cfg.rescore_every and self.win_size >= self.cfg.min_calib:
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
        self._add(obs)
        if self.tau is None and self.win_size >= self.cfg.min_calib:
            self.rescore(agent)  # first calibration as soon as the window is large enough
        if self.tau is not None and s < self.tau:
            self.n_alarms += 1
            self.n_expert_steps += 1
            self.expert_left = self.cfg.takeover_steps - 1
            return True
        return False

    def rescore(self, agent):
        """Re-score the window with the current critic/policy and recompute tau."""
        scores = q_score(agent, self.win[: self.win_size])
        # alarm iff s < tau  <=>  nonconformity -s exceeds its finite-sample (1 - alpha) quantile
        self.tau = -conformal_quantile(-scores, self.cfg.alpha)
        self.steps_since_rescore = 0
        self._win_scores = scores

    def _add(self, obs):
        self.win[self.win_ptr] = obs
        self.win_ptr = (self.win_ptr + 1) % self.cfg.window
        self.win_size = min(self.win_size + 1, self.cfg.window)

    def stats(self):
        """Cumulative switch statistics for the log."""
        out = dict(tau=self.tau, n_decisions=self.n_decisions, n_alarms=self.n_alarms,
                   n_expert_steps=self.n_expert_steps,
                   alarm_rate=self.n_alarms / max(self.n_decisions, 1),
                   expert_frac=self.n_expert_steps / max(self.n_steps, 1),
                   last_score=self.last_score)
        if getattr(self, "_win_scores", None) is not None:
            out.update(win_score_mean=float(self._win_scores.mean()), win_score_min=float(self._win_scores.min()))
        return out
