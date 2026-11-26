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
Switch to expert when `s_t < tau`, where `tau` = alpha-quantile of a calibration window:
- **population** = decision points of the deployed (mixed) controller: learner-controlled,
  post-burn-in states, including the state at which an alarm fired. Not expert-controlled
  states, not offline data, not pure-learner rollouts. This is exactly the distribution alarms
  are tested on, so calibration and test match despite interventions shaping visitation.
- **window** = last W such states (W ~ a few episodes' worth), stored as raw observations.
- **re-scoring** = every N env steps, recompute `s_i` for all window states with the *current*
  critic and policy, then recompute `tau` (finite-sample corrected, `conformal_quantile`).
  This removes critic scale drift (offline Q -> ~400 online) exactly; the state distribution
  lags by at most W steps.
- resulting alarm rate is ~alpha per decision point as long as the policy changes slowly
  relative to W; budget in expert steps ~ (alarm rate) x (takeover length k). The rate is
  approximate, not guaranteed under drift -> log realised expert-step fraction and check it.

### Handback (first version)
Expert controls for a fixed k steps, then control returns to the learner; the next decision
point is the first learner step after handback.

### Knobs
alpha (target alarm rate), W (window size), N (re-score period), m (burn-in), k (takeover length).

### Not chosen (for now)
- fixed calibration set (offline data / initial rollouts): goes stale as Q scale drifts
- absolute threshold Q < c / (1 - gamma): fragile to backward motion and overestimation; ablation only
- online alpha tracking (adaptive conformal): would give a long-run budget guarantee; revisit if the
  realised expert fraction drifts from alpha
- value-drop / TD-surprise scores: cleaner w.r.t. the speed confound but reactive; revisit if
  Q level wastes budget on slow-but-safe states
