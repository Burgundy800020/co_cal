import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from safe_f2o.intervention import conformal_quantile
from safe_f2o.replay_buffer import ReplayBuffer
from safe_f2o.td3_bc import TD3BC


def test_conformal_quantile():
    assert conformal_quantile(np.arange(100), 0.1) >= 89


def test_td3bc_update():
    buf = ReplayBuffer(3, 2, 500)
    buf.add_batch(np.random.randn(500, 3), np.random.uniform(-1, 1, (500, 2)), np.random.randn(500),
                  np.random.randn(500, 3), np.zeros(500))
    agent = TD3BC(3, 2, 1.0)
    for _ in range(4):
        s = agent.update(buf, 32)
    assert "actor_loss" in s


def test_q_switch():
    from safe_f2o.intervention import QSwitch, QSwitchConfig, q_score
    np.random.seed(0)
    agent = TD3BC(3, 2, 1.0)
    cfg = QSwitchConfig.from_dict(dict(alpha=0.05, episodes=10, steps_per_episode=20, burn_in=5,
                                       takeover_steps=4))
    sw = QSwitch(cfg, 3)
    expert, t = [], 0
    for step in range(5000):
        expert.append(sw.decide(agent, np.random.randn(3).astype(np.float32), t))
        if step < 10 * 50:
            assert sw.tau is None                                   # no alarms before E episodes
        t = (t + 1) % 50
        if t == 0:
            sw.reset_episode()
    expert = np.array(expert)
    assert not expert.reshape(-1, 50)[:, :5].any()                  # burn-in: learner only
    assert len(sw.window) == 10 and all(len(o) == 20 and 20 <= n <= 45 for o, n in sw.window)  # n < 45 if takeovers
    assert sw.tau is not None and abs(sw.n_alarms / sw.n_decisions - 0.05) < 0.03  # stationary -> ~alpha
    assert sw.n_expert_steps == expert.sum()
    # tau is the lower alpha-quantile of the re-scored window
    pts, w = sw.window_data()
    s = q_score(agent, pts)
    sw.rescore(agent)
    assert 0.05 - 2 / len(s) <= np.mean(s < sw.tau) <= 0.05            # equal weights: finite-sample conservative


def test_weighted_conformal_quantile():
    from safe_f2o.intervention import conformal_quantile, weighted_conformal_quantile
    r = np.random.default_rng(0).normal(size=200)
    k = int(np.ceil(201 * 0.95))                                      # equal weights: standard split conformal
    assert weighted_conformal_quantile(r, np.ones(200), 0.05) == np.sort(r)[k - 1]
    assert weighted_conformal_quantile(r, np.ones(200), 0.05) <= conformal_quantile(r, 0.05)
    # two "episodes": 100 low scores of a short episode (weight 1) and 100 high of a long one (weight 9)
    s = np.r_[np.zeros(100), np.ones(100)]
    w = np.r_[np.ones(100), 9 * np.ones(100)]
    # unweighted, the 0.5 tail is all zeros; weighted, zeros hold only ~10% of the mass
    assert weighted_conformal_quantile(-s, np.ones(200), 0.5) == 0.0   # -s: lower tail of s
    assert weighted_conformal_quantile(-s, w, 0.5) == -1.0


def test_q_switch_weights():
    from safe_f2o.intervention import QSwitch, QSwitchConfig
    agent = TD3BC(3, 2, 1.0)
    sw = QSwitch(QSwitchConfig(episodes=2, steps_per_episode=10, burn_in=0), 3)
    for L in (100, 4):                                               # long episode, then a short crash
        for t in range(L):
            sw.decide(agent, np.zeros(3, np.float32), t)
        sw.reset_episode()
    pts, w = sw.window_data()
    assert len(pts) == 14 and np.allclose(w, np.r_[np.full(10, 10.0), np.ones(4)])
    assert sw.stats()["window_steps"] == 104


def test_alpha_schedule():
    from safe_f2o.intervention import QSwitchConfig
    c = QSwitchConfig.from_dict(dict(alpha_start=0.1, alpha_end=0.02, alpha_anneal_steps=100))
    assert c.alpha_at(0) == 0.1 and abs(c.alpha_at(50) - 0.06) < 1e-12 and c.alpha_at(500) == 0.02
    assert QSwitchConfig.from_dict(dict(alpha=0.03)).alpha_at(0) == 0.03


def test_q_switch_reservoir():
    from safe_f2o.intervention import QSwitch, QSwitchConfig
    agent = TD3BC(3, 2, 1.0)
    sw = QSwitch(QSwitchConfig(episodes=200, steps_per_episode=20, burn_in=5), 3, seed=1)
    for _ in range(200):                                            # 95 decision points (t = 5..99)
        for t in range(100):
            sw.decide(agent, np.array([t, 0, 0], np.float32), t)
        sw.reset_episode()
    ts = sw.window_data()[0][:, 0]
    assert ts.min() >= 5 and len(ts) == 200 * 20
    assert abs(ts.mean() - 52) < 2                                   # uniform over 5..99
    sw = QSwitch(QSwitchConfig(episodes=2, steps_per_episode=20, burn_in=5), 3)  # not full -> no alarms
    for t in range(12):                                             # short episode: keeps all 7 points
        sw.decide(agent, np.array([t, 0, 0], np.float32), t)
    sw.reset_episode()
    assert len(sw.window[-1][0]) == 7 and sw.window[-1][1] == 7


class _ToyEnv:
    """1-step-reward toy env: obs ~ N(0, 1)^3, terminates when |obs[0]| > 2 (else truncates at 20 steps)."""
    def __init__(self):
        from gymnasium.spaces import Box
        self.observation_space = Box(-np.inf, np.inf, (3,), np.float32)
        self.action_space = Box(-1.0, 1.0, (2,), np.float32)
        self.rng, self.t = np.random.default_rng(0), 0

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        return self.rng.normal(size=3).astype(np.float32), {}

    def step(self, a):
        self.t += 1
        o = self.rng.normal(size=3).astype(np.float32)
        return o, -float(np.sum((a - np.tanh(o[:2])) ** 2)), bool(abs(o[0]) > 2), self.t >= 20, {}


def test_dagger():
    from safe_f2o.dagger import DAggerConfig, convergence_point, run_dagger

    class Log:
        rows = []
        def log(self, **kw): self.rows.append(kw)

    __import__("torch").manual_seed(0)
    np.random.seed(0)
    agent, lg = TD3BC(3, 2, 1.0), Log()
    expert_fn = lambda o: np.tanh(o[:2])
    cfg = DAggerConfig(total_steps=1000, steps_per_round=200, updates_per_round=200, batch_size=64, lr=1e-3,
                       beta=0.5, beta_decay=0.5, eval_episodes=2, expert_eval_episodes=2)
    out = run_dagger(agent, _ToyEnv(), _ToyEnv(), cfg, expert_fn, logger=lg)
    rounds = [r for r in lg.rows if r["kind"] == "round"]
    eps = [r for r in lg.rows if r["kind"] == "episode"]
    assert len(rounds) == 5 and out["n_labels"] == 1000 and out["n_rounds"] == 5
    assert [r["beta"] for r in rounds] == [0.5, 0.25, 0.125, 0.0625, 0.03125]
    assert rounds[-1]["label_mse"] < rounds[0]["label_mse"] / 2           # learner imitates the expert
    assert out["n_terminations"] == sum(e["terminated"] for e in eps) > 0
    assert out["n_terminations_expert"] == sum(e["terminated_under_expert"] for e in eps)
    assert 0 < out["n_expert_steps"] < 1000
    ev = [dict(mean_return=x) for x in (1, 5, 2, 6, 7)]
    assert convergence_point(ev, 5)["mean_return"] == 5 and convergence_point(ev, 5, 2)["mean_return"] == 6
    assert convergence_point(ev, 8) is None


def test_recovery_restore():
    """Restoring a saved MuJoCo state reproduces the trajectory (Ant-v5)."""
    import gymnasium as gym
    from safe_f2o.recovery import restore, sim_state
    env = gym.make("Ant-v5")
    for k in range(5):
        obs, _ = env.reset(seed=k)
        rng = np.random.default_rng(k)
        for _ in range(20 + 10 * k):
            obs, *_ = env.step(rng.uniform(-1, 1, 8).astype(np.float32))
        qpos, qvel = sim_state(env)
        acts = rng.uniform(-1, 1, (20, 8)).astype(np.float32)
        ref = [env.step(a)[0] for a in acts]
        assert np.array_equal(restore(env, qpos, qvel, seed=99, obs=obs), obs)
        assert all(np.allclose(env.step(a)[0], r, atol=1e-8) for a, r in zip(acts, ref))
