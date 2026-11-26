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
    cfg = QSwitchConfig(alpha=0.05, window=500, rescore_every=100, burn_in=5, takeover_steps=4, min_calib=200)
    sw = QSwitch(cfg, 3)
    expert, t = [], 0
    for _ in range(5000):
        expert.append(sw.decide(agent, np.random.randn(3).astype(np.float32), t))
        t = (t + 1) % 50
        if t == 0:
            sw.reset_episode()
    expert = np.array(expert)
    assert not expert.reshape(-1, 50)[:, :5].any()                  # burn-in: learner only
    assert sw.tau is not None and abs(sw.n_alarms / sw.n_decisions - 0.05) < 0.03  # stationary -> ~alpha
    assert sw.n_expert_steps == expert.sum()
    # tau is the lower alpha-quantile of the re-scored window
    s = q_score(agent, sw.win[: sw.win_size])
    sw.rescore(agent)
    assert abs(np.mean(s < sw.tau) - 0.05) < 0.01
