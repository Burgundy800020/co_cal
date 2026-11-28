# Q-Switch: paper-style pseudocode

Paper-style version of `notes/qswitch_algo.md` (implementation-level pseudocode) and
`src/safe_f2o/intervention/q_switch.py` + `src/safe_f2o/online.py`. Design rationale: `notes/switch_signal.md`.

```
Algorithm 1  Q-Switch: offline-to-online fine-tuning with budgeted expert takeovers
─────────────────────────────────────────────────────────────────────────────────────────────
Input:  offline data D_off;  learner (π_θ, Q_φ1, Q_φ2) pretrained with TD3+BC on D_off;
        frozen expert π_E;  alarm-rate schedule α(t);  BC-weight schedule β(t);
        window size E (episodes), H (samples per episode), burn-in m, takeover length k

Score:  q(s) := min_j Q_φj(s, π_θ(s))      ▷ learner's own critic at its deterministic action

 1: D_on ← ∅;   W ← ∅  (calibration window);   τ ← −∞  (no alarms until W holds E episodes)
 2: for episode = 1, 2, … do
 3:     s_0 ~ ρ_0;   R ← ∅ (reservoir);   n ← 0 (# decision points);   c ← 0 (expert steps left)
 4:     for h = 0, 1, … until termination or time limit do
 5:         if c > 0 then                                    ▷ inside a takeover
 6:             a_h ← π_E(s_h);   c ← c − 1
 7:         else if h < m then                               ▷ burn-in: not a decision point
 8:             a_h ← π_θ(s_h) + ε
 9:         else                                             ▷ decision point
10:             add s_h to R by reservoir sampling (|R| ≤ H);   n ← n + 1
11:             if q(s_h) < τ then                           ▷ alarm: expert takes over for k steps
12:                 a_h ← π_E(s_h);   c ← k − 1
13:             else
14:                 a_h ← π_θ(s_h) + ε
15:         execute a_h, observe r_h, s_{h+1}, d_h
16:         D_on ← D_on ∪ {(s_h, a_h, r_h, s_{h+1}, d_h)}  ▷ expert and learner transitions alike
17:         B ← ½ batch from D_off ∪ ½ batch from D_on      ▷ symmetric sampling
18:         TD3 update on B, actor loss  −λ Q_φ1(s, π_θ(s)) + β(t) ‖π_θ(s) − a‖²
19:     W ← W ∪ {(R, n)};   drop the oldest episode if |W| > E
20:     if |W| = E then                                      ▷ re-score the window with the current critic
21:         Z ← {(s, n_i / |R_i|) : (R_i, n_i) ∈ W, s ∈ R_i}  ▷ each point weighted by the steps it stands for
22:         τ ← lower α(t)-quantile of {q(s)} over Z, by weighted conformal quantile
─────────────────────────────────────────────────────────────────────────────────────────────
ε ~ N(0, σ²I) exploration noise;  λ = α_TD3+BC / mean_B |Q|;  actor updates delayed, and
critic-only for the first T_warm steps.
```

## Design choices it encodes

- **Score (line "Score").** Plain task Q: with a per-step healthy bonus, an upcoming termination
  removes most of the discounted return, so a low Q already flags danger. Deterministic action
  (judge the policy, not the exploration noise); min over twin critics for pessimism. The
  threshold is a quantile, so any monotone rescaling of Q is irrelevant.
- **Calibration population (lines 9-10).** Only *decision points* — learner-controlled,
  post-burn-in states, including those where an alarm fires — enter the window. That is exactly
  the distribution alarms are tested on, so calibration matches test even though takeovers
  shape the visited states. Expert-controlled and burn-in steps are excluded.
- **Episode window (lines 10, 19).** Within-episode states are highly correlated, so `τ` rests
  on the last E episodes rather than the last N steps; H uniform samples per episode (reservoir)
  keep each episode representative without over-weighting the steps before a fall.
- **Step weighting (line 21).** A point from an episode with n decision points and |R| samples
  stands for n/|R| steps, so the window matches the deployed step distribution and short
  (often crashing, low-Q) episodes are not over-represented.
- **Re-scoring (lines 20-22).** Window states are stored, not their scores; every episode they are
  re-scored with the current critic and policy, so `τ` tracks the drifting Q scale
  (offline Q → online Q) with at most one episode of lag.
- **Budget (lines 11-12, 22).** Alarm rate per decision point ≈ α(t), so the expert-step fraction
  ≈ k · α(t). α(t) is annealed linearly from α_start to α_end: more help early, when the policy
  fails most.
- **Learning from the expert (lines 16-18).** Expert transitions go into the same online buffer as
  the learner's. The BC term is over every sampled action (offline, learner, expert) with weight
  β(t) — there is no separate expert-only BC loss.

## Hyperparameters (`configs/qswitch_ant_medium.yaml`)

| symbol | meaning | value |
|---|---|---|
| α(t) | target alarm rate per decision point | 0.05 → 0.01 linearly over 160k steps |
| E | episodes in the calibration window | 10 |
| H | decision points sampled per episode | 100 |
| m | burn-in steps per episode | 15 |
| k | expert steps per takeover | 15 |
| β(t) | BC weight | 1.0 → 0.7 linearly over 160k steps |
| α_TD3+BC | Q-term normaliser | 1.0 |
| T_warm | critic-only warm-up steps | 5k |
