# Q-Switch: algorithm (pseudocode)

Python-style pseudocode of the switching mechanism (`src/safe_f2o/intervention/q_switch.py`).
Rationale and design discussion: `notes/switch_signal.md`.

## Hyperparameters

```python
alpha_start, alpha_end, alpha_anneal_steps   # target alarm rate per decision point, linear schedule
E    # episodes in the calibration window
H    # decision points sampled (uniformly) per episode
m    # burn-in: first m steps of every episode are never decision points
k    # takeover length: expert steps per alarm
```

## Score and alpha schedule

```python
def score(o):
    a = pi(o)                                   # learner's deterministic action (no exploration noise)
    return min(Q1(o, a), Q2(o, a))              # learner's critic; low score = policy looks unreliable

def alpha(t):                                   # t: env steps so far
    if t >= alpha_anneal_steps: return alpha_end
    return alpha_start + t / alpha_anneal_steps * (alpha_end - alpha_start)
```

## State

```python
window      = deque(maxlen=E)   # completed episodes: (sampled_obs[k_i], n_i), k_i = min(n_i, H)
reservoir   = []                # current episode's uniform sample of <= H decision-point obs
n_cur       = 0                 # decision points seen in the current episode
tau         = None              # threshold; None -> no alarms (window not yet full)
expert_left = 0                 # remaining steps of the current takeover
window_changed = False
```

## Per step: who acts

```python
def decide(o, t, t_ep):                          # t: env step, t_ep: steps into the episode
    if window_changed and len(window) == E:
        rescore(t)                               # once per episode (window only changes at episode end)

    if expert_left > 0:                          # inside a takeover: not a decision point
        expert_left -= 1
        return EXPERT
    if t_ep < m:                                 # burn-in: learner acts, not a decision point
        return LEARNER

    # decision point
    s = score(o)
    reservoir_add(o)                             # sampled even if an alarm fires now
    if tau is not None and s < tau:              # alarm -> takeover of k steps (this one included)
        expert_left = k - 1
        return EXPERT
    return LEARNER
```

## Episode bookkeeping

```python
def reservoir_add(o):                            # uniform sample of min(n_cur, H) decision points
    if n_cur < H:
        reservoir.append(o)
    else:
        j = randint(0, n_cur)                    # inclusive
        if j < H:
            reservoir[j] = o
    n_cur += 1

def end_episode():
    window.append((reservoir.copy(), n_cur))     # oldest episode drops out once len == E
    reservoir.clear(); n_cur = 0
    expert_left = 0                              # takeovers never cross episode boundaries
    window_changed = True
```

## Threshold (re-scored with the current critic/policy)

```python
def rescore(t):
    points, weights = [], []
    for sampled_obs, n_i in window:
        if len(sampled_obs) == 0: continue       # episode ended inside the burn-in
        points  += sampled_obs
        weights += [n_i / len(sampled_obs)] * len(sampled_obs)   # each point stands for n_i/k_i steps
    if not points:
        tau = None
    else:
        scores = [score(o) for o in points]       # current critic: removes Q-scale drift
        # lower alpha-quantile of s  ==  (1 - alpha)-quantile of nonconformity -s
        tau = -weighted_conformal_quantile([-s for s in scores], weights, alpha(t))
    window_changed = False

def weighted_conformal_quantile(r, w, alpha):     # weighted split conformal (Tibshirani et al. 2019)
    w_test = mean(w)                              # equal weights -> ceil((n+1)(1-alpha))-th smallest r
    sort r ascending (carry w)
    cdf = cumsum(w) / (sum(w) + w_test)
    j = first index with cdf[j] >= 1 - alpha
    return r[min(j, n - 1)]                       # unreachable level -> largest r (tau = min score)
```

## Properties / known issues

- Alarm rate per decision point ~ alpha(t) (on the window's step distribution); expert-step
  fraction ~ alpha(t) * k.
- No alarms until E episodes completed; burn-in steps are never protected.
- Q's low tail can be dominated by "stuck" non-terminating states (Ant lying low, z ~ 0.27); with
  step weighting a single stuck 1000-step episode can pull `tau` far down for E episodes
  (run 20261126-162453: `tau` < 0 in 58 / 199 log points).
