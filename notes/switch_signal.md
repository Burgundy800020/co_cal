# Switch Signal

Designing a good signal to switch to expert during online training.
General idea: use conformal calibration on Q-values. 
When Q(s, a) is smaller than its alpha quantile.

Question: quantile over what distribution. Q-distribution is changing
throughout training because pi is changing througout training.  


## Chosen strategy: Q level + re-scored sliding-window quantile

### Why plain task Q (no separate failure critic)
In Ant / Walker2d the reward has a healthy bonus (1 per step) and termination cuts all future
reward. With gamma = 0.99, a fall ~50 steps ahead already removes ~60% of Q, so Q itself carries
an early termination signal. Known confounds: Q is also low when the agent is slow/backwards, and
the critic can overestimate near falls (O2O film: seed4 terminated at Q ~ 105; seed2 survived Q = -37).

### Score
`s_t = min(Q1, Q2)(s_t, pi(s_t))`
- deterministic policy action, not the noisy executed action (we judge the policy, not the exploration)
- min of the twin critics: free pessimism against overestimation in unfamiliar states
- burn-in: ignore the first m steps of each episode (agent starts at rest -> low Q but not risky);
  these steps are neither alarm candidates nor calibration points
- normalisation is irrelevant: a quantile threshold is invariant to any monotone rescaling of Q

### Threshold: which distribution the quantile is over
Switch to expert when `s_t < tau`, where `tau` = lower alpha-quantile of a calibration window.
This is the only rule used.
- **population** = decision points of the deployed (mixed) controller: learner-controlled,
  post-burn-in states, including the state at which an alarm fired. Not expert-controlled
  states, not offline data, not pure-learner rollouts. This is the distribution alarms are
  tested on, so calibration and test match despite interventions shaping visitation.
- **window** = the last E completed episodes; from each, H of its decision points sampled
  uniformly at random (reservoir sampling during the episode; all of them if it has fewer than H).
  Stored as normalised observations, so the window is at most E x H states.
  - why episodes: states within an episode are strongly correlated, so the effective sample
    size is ~ the number of episodes, not the number of states. E sets how many independent
    episodes `tau` rests on; H only sets how finely each episode is represented.
  - why uniform within an episode: keeps each episode's contribution representative of its
    states (unlike "last H steps", which over-represents pre-termination states and makes the
    alarm rate depend on the termination frequency).
  - E trades sample size against staleness: E episodes reach back ~ E x (mean episode length)
    env steps of older policies.
- **re-scoring** = at the end of each episode (when it is committed to the window), recompute
  `s_i` for all window states with the *current* critic and policy, then recompute `tau`
  (finite-sample corrected, `conformal_quantile`). Removes critic scale drift
  (offline Q -> ~400 online) up to one episode: within an episode `tau` is fixed while the test
  score uses the current critic (<= 1000 updates apart). The state distribution lags by E episodes.
- **alpha schedule**: alpha is annealed linearly from alpha_start to alpha_end over
  alpha_anneal_steps env steps (applied at each re-score, i.e. once per episode). Motivation
  (run 20261126-154810, constant alpha = 0.05): too few interventions early, when the policy fails
  most, and a rising expert share late. Part of that pattern is the episode-weighting bias below
  (realised rate 0.4% at 0-25k -> 3.3% at 150-200k), so the schedule partly compensates for it.
- **cold start**: no alarms until the window holds E completed episodes (the learner acts alone
  meanwhile). An episode that ends inside the burn-in contributes no points.
- **alarm rate** ~alpha per decision point only approximately:
  - finite-sample correction makes it slightly conservative (<= alpha on the window);
  - policy drift between window and test;
  - episode weighting: every episode contributes <= H points regardless of length, so short
    (often crashing, low-Q) episodes are over-represented per state vs. the deployed step
    distribution -> `tau` pulled down -> realised rate tends to fall below alpha. Correctable
    later by weighting each point by (episode decision points / points sampled).
  Budget in expert steps ~ (alarm rate) x k -> log the realised expert-step fraction and check it.

### Handback (first version)
Expert controls for a fixed k steps (cut short if the episode ends), then control returns to
the learner; the next decision point is the first learner step after handback.

### Knobs
alpha_start / alpha_end / alpha_anneal_steps (target alarm-rate schedule), E (episodes in window),
H (sampled decision points per episode), m (burn-in), k (takeover length).
Config (configs/qswitch_ant_medium.yaml): alpha 0.1 -> 0.02 over 100k steps, E 10, H 100, m 25, k 10.
With E x H = 1000 points, an alpha = 2% tail is ~20 points.

### Not chosen (for now)
- fixed calibration set (offline data / initial rollouts): goes stale as Q scale drifts
- window of the last W steps: episode count varies with episode length
- last H steps of terminated episodes only: calibrates recall, not budget; terminations are rare,
  so the store is either stale or tiny, and it is biased towards falls the switch missed
- last H steps of every episode: over-represents pre-termination states, so the alarm rate drifts
  with the termination frequency
- absolute threshold Q < c / (1 - gamma): fragile to backward motion and overestimation; ablation only
- online alpha tracking (adaptive conformal): would give a long-run budget guarantee; revisit if the
  realised expert fraction drifts from alpha
- value-drop / TD-surprise scores: cleaner w.r.t. the speed confound but reactive; revisit if
  Q level wastes budget on slow-but-safe states
