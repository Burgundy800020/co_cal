# Final paper plan — "Learning with Fewer Falls: Offline-to-Online RL with Budgeted Expert Intervention"

Authors: Yizhou Wang, Melody Gao. NeurIPS 2024 template (`main.tex`, `neurips_2024.sty`, use `[final]` or
`[preprint]` option so author names show).

Length: **6–7 pages including references, appendix excluded.** NeurIPS body text ≈ 5.5 lines/inch,
one full-width 3-panel figure ≈ 1/3 page, Algorithm 1 ≈ 0.4 page.

Sources: `writeups/project_poster.pdf` (text cache: `writeups/project_poster.txt`), midpoint report
(`writeups/10_703_mid_point_report_template/main.tex`), `notes/switch_signal.md`, `notes/qswitch_algo.md`,
`notes/qswitch_pseudocode.tex`, `notes/cost_to_4000.tex`, `results/`.

---

## Page budget

| Section | Pages |
|---|---|
| Title, abstract | 0.4 |
| 1 Introduction (+ Fig. 1 schematic) | 0.9 |
| 2 Related work | 0.5 |
| 3 Problem setup | 0.4 (written) |
| 4 Method (+ Algorithm 1) | 1.9 (written; budget was 1.5) |
| 5 Experiments (+ Fig. 2, Table 1) | 2.0 (written; Walker2d TODOs) |
| 6 Limitations and future work | 0.6 (written, ~530 words) |
| 7 Conclusion | 0.15 |
| References (~15 entries) | 0.6 |
| **Total** | **≈ 6.65** |
| Appendix (not counted) | as needed |

If over budget, cut first: the cumulative-terminations panels (move to appendix), then trim Related work.

---

## Title / abstract (~150 words)
- Problem: O2O fine-tuning improves offline policies but each online failure (robot fall) is costly.
- Idea: Q-switch — learner's own critic scores its action; when the score falls below an adaptive,
  conformally calibrated threshold, a budgeted expert takes over for k steps; all transitions
  go to one replay buffer, and fine-tuning is TD3+BC with annealed BC weight.
- Headline: Ant — reach return 4000 with **57 ± 25 vs 235 ± 44** online terminations (−76%);
  Walker2d — **96 ± 14 vs 139 ± 23** (−31%). 5 seeds each.
- One clause on the expert-share caveat (see Open issue B) once its framing is settled.

## 1 Introduction
1. Motivation: O2O RL (TD3+BC → TD3, RLPD) improves offline policies, but most of the online cost is
   failures, not steps. Ant O2O: ~70% of training episodes end in a fall; terminations pile up
   fastest early, when the policy is weakest (midpoint result).
2. Expert help exists in practice (teleoperator, safety controller), but it is limited.
   ThriftyDAgger shows how to spend a limited human budget in imitation; we transfer the idea to RL fine-tuning.
3. Key observation: with a survival bonus and γ = 0.99, termination truncates future reward, so
   Q(s, π(s)) itself drops before a fall (midpoint rollout: ~10 steps of warning).
4. Challenge: Q's scale drifts greatly during fine-tuning (~250 → ~415 on Ant), so a fixed threshold fails →
   adaptive, re-scored conformal threshold.
5. Contributions (bullets):
   - Q-switch: a gating rule that needs no extra networks and uses an episode-aware, re-scored, weighted conformal quantile of the learner's own Q.
   - An evaluation protocol that measures cost in online terminations ("cost to reach return R").
   - On Ant and Walker2d, it matches baseline return with 76% / 31% fewer terminations.
- **Fig. 1** (poster p.1 schematic, `p1_5_Image10.jpg`; regenerate as vector if possible): Q trace,
  threshold τ, alarm → k-step expert takeover → handback, counterfactual failure. Half-width wrapfigure
  or full-width short strip.

## 2 Related work (3 short paragraphs)
- **Offline-to-online RL**: TD3+BC (Fujimoto & Gu 2021), RLPD symmetric sampling (Ball et al. 2023);
  optionally IQL / Cal-QL / AWAC as one-liners. Ours: the same backbone plus an intervention channel.
- **Interactive imitation with gating**: DAgger (Ross et al. 2011), HG-DAgger, SafeDAgger, EnsembleDAgger,
  ThriftyDAgger (novelty + risk gating, budget-aware threshold). Difference: our learner trains with RL
  reward. The expert only provides transitions and is never a labelling oracle on every state.
- **Safe exploration / recovery and conformal calibration**: Recovery RL (Thananjeyan et al. 2021) and
  constrained RL (brief). Weighted split conformal (Tibshirani et al. 2019), conformal risk control
  (Angelopoulos et al. 2024), adaptive conformal inference (Gibbs & Candès 2021) as the online-α
  alternative.

## 3 Problem setup
- MDP with terminal failure set; offline dataset D_off; offline-pretrained learner (π_θ, Q_φ1, Q_φ2).
- Expert π_E that can be queried by *taking control* (its transitions are executed and logged).
- Cost = number of online terminations during training (true terminations only, not time-limit truncations).
  Secondary costs: env steps and expert-controlled steps / alarms.
- Objective: reach a target evaluation return (learner alone, no expert at eval time) with as few
  terminations as possible. Metric: **cost to reach R = 4000**, and return vs. cumulative terminations.

## 4 Method
### 4.1 Fine-tuning backbone (shared by baseline and ours)
TD3+BC actor loss −λQ + β(t)‖π(s) − a‖², λ = α/mean|Q|. BC weight β(t) is annealed. Fresh optimisers. 5k
critic-only warmup steps. Batches are 50/50 from D_off/D_on (symmetric sampling). Expert transitions go into the same
D_on, with no separate expert-only BC loss. States are normalised with offline-dataset statistics.

### 4.2 Score
q(s) = min_j Q_φj(s, π_θ(s)): uses the deterministic policy action and the twin-critic min for pessimism.
Explain why task Q carries a failure signal (survival bonus, γ = 0.99: a fall 50 steps ahead removes about 60% of Q).
Note the confounds: Q is also low for slow but safe states, and Q may be overestimated near falls.

### 4.3 Adaptive threshold (core technical content)
- Decision points: learner-controlled steps after a burn-in of m steps.
- Calibration population = the decision points of the deployed mixed controller, so the calibration
  and test distributions match.
- Window of the last E episodes, with H points per episode by reservoir sampling. Episodes are the unit
  of effective sample size because steps within an episode are correlated.
- Each point is weighted by n_i/|R_i|, which removes the over-representation of short (crashing) episodes.
- Re-scoring: every episode end, all window states are re-scored with the current critic and policy → removes Q-scale drift.
- τ = weighted conformal lower α(t)-quantile; α annealed 0.10 → 0.01 (more help early, when failures
  concentrate). Expected expert-step fraction ≈ α·k.
- **Fig. 3 (small, half-width)**: critic Q during fine-tuning (`results/figures/misc/q_value.png`,
  poster p.5) — motivates re-scoring.

### 4.4 Takeover and handback
Fixed k-step takeover, never crossing an episode boundary. Control then returns to the learner, and
the next learner step is a decision point.

### 4.5 Expert
How it was built: O2O fine-tuned policy (seed 2) further trained with resets to "recovery states"
taken 5–50 steps before failures (`results/expert_recovery_ant_medium`). It mimics a human who knows how to
recover. Its own training cost is discussed in §6.

- **Algorithm 1** (from `notes/qswitch_pseudocode.tex`, poster p.4) — ~0.4 page.

## 5 Experiments
### 5.1 Setup
- Envs: Gymnasium MuJoCo Ant, Walker2d (true failure terminations). Datasets: Minari `mujoco/{ant,walker2d}/medium-v0`.
- Offline checkpoints: TD3+BC, 20k (Ant) / 16k (Walker2d) gradient steps. Ant offline return 601 ± 62
  (wide per-episode spread: some ≈5000, many falls immediately).
- Baselines: (i) O2O TD3+BC (same backbone, no expert); (ii) DAgger (see Open issue C).
- Ours: Q-switch with α = 0.10→0.01 and α = 0.05→0.01; E = 10, H = 100, m = 15, k = 15.
- 5 seeds, mean ± 1 std. Full hyperparameter table in the appendix. CPU-only compute.

### 5.2 Main results
- **Fig. 2** (full width): 2 rows (Ant, Walker2d) × 3 panels — return vs. env steps, return vs. online
  terminations, cumulative terminations vs. env steps (poster p.6). If space is tight, keep 2 columns and move panel 3 to the appendix.
- **Table 1**: cost to reach 4000, Ant and Walker2d merged (poster p.7–8, `notes/cost_to_4000.tex`):
  seeds reaching, alarms, expert steps, env steps, online terminations.
- Text: Ant needs 76% fewer terminations and 54% fewer env steps. Walker2d with α = 0.10 needs 31% fewer
  terminations. Walker2d with α = 0.05 gives no gain (151 vs 139), which suggests too few early alarms: discuss honestly.

### 5.3 Analysis (pick what fits, ~0.4 page)
- α ablation (0.10 vs 0.05) → the initial alarm rate matters more than the final one.
- Where the terminations happen: learner-controlled vs. expert-controlled (`n_terminations_expert` in done.json).
  This ties to the "takeovers start too late" limitation.
- Realised alarm rate vs. target α (switch_alarm_rate in logs).
- DAgger comparison (Open issue C).

## 6 Limitations and future work (from poster p.9)
- Simulation only. Transfer to physical robots is untested.
- The expert has a cost: it needs online training (164 terminations for the recovery expert, on top of
  the O2O run it starts from), or data collection.
- Takeovers can start too late: low Q may flag a state only after recovery is already hard.
- Expert share of control is high (Open issue B).
- Future work: compare intervention rules at an equal number of expert steps, train the expert on
  states where alarms fire, use online-α tracking (ACI) for a long-run budget guarantee, and test on hardware.

## 7 Conclusion
Two or three sentences.

## Appendix (not counted)
A. Hyperparameter table (offline, O2O, Q-switch, DAgger). B. Offline TD3+BC training curves
(`results/figures/td3bc_*_training.png`). C. Expert construction and its training curve
(`results/expert_recovery_ant_medium/figures/`). D. DAgger details. E. Q-overlaid rollout frames (midpoint
appendix). F. The Q-switch design choices we rejected (from `notes/switch_signal.md`: fixed calibration set, last-W-steps window,
absolute threshold, …). G. Compute.

## References (~15)
Ball+ 2023 (RLPD); Fujimoto & Gu 2021 (TD3+BC); Fujimoto+ 2018 (TD3); Hoque+ 2021 (ThriftyDAgger);
Ross+ 2011 (DAgger); Kelly+ 2019 (HG-DAgger); Zhang & Cho 2017 (SafeDAgger); Menda+ 2019 (EnsembleDAgger);
Thananjeyan+ 2021 (Recovery RL); Tibshirani+ 2019 (weighted conformal); Angelopoulos+ 2024 (CRC);
Gibbs & Candès 2021 (ACI); Kostrikov+ 2022 (IQL) / Nakamoto+ 2023 (Cal-QL); Towers+ (Gymnasium), Minari; Todorov+ 2012 (MuJoCo).
Reuse entries from `writeups/10_703_mid_point_report_template/main.bib` where present.

---

## Open issues to settle before/while writing

**A. BC-weight confound (Ant).** Q-switch runs use BC weight 1.0 → 0.7 over 160k steps. The O2O baseline
uses 0.5 → 0.3 over 200k. Part of the gap may come from stronger BC, not from the expert. Options: run O2O
with 1.0 → 0.7 (preferred), or state it as a limitation and argue that the midpoint found weaker BC was
needed for O2O to improve. Walker2d O2O used 2.0 → 1.0, so check the Walker Q-switch config too.

**B. Expert share of control is large.** *[Addressed in `sections/limitations.tex`: conceded, explained by recoverability, future work = envs recoverable in 1–3 steps.]* Ant α = 0.10, seed 0 (done.json): 4143 alarms, 61k expert steps of
160k (38% expert fraction), with a realised alarm rate of 4.2%. Also, **92 of its 106 terminations
happened during expert control**. The poster's "Interventions" row counts alarms, not expert steps; with
k = 15 the expert steps are about 15×. The paper must (1) report expert steps explicitly, (2) name the
budget honestly, and (3) explain the many terminations under expert control (takeovers start too late, or the
expert is weak in those states). This matters for how strongly the abstract states the claim.

**C. DAgger is the uncomfortable baseline.** *[Addressed in `sections/limitations.tex`: stronger access model, but Q-switch used more expert data; no claim of beating imitation at equal expert data.]* `results/dagger_ant_medium`: reaches 4057 (≥ 0.9 × expert) after
10k steps with **19 terminations**, from 1 seed. Its cost is 10k expert *labels* (the expert labels every visited
state), and its expert is O2O seed 2, not the recovery expert. Decide on a framing: different access model
(the labelling oracle is much stronger than takeover access), a different cost axis (labels), and a policy capped at the
expert's level. It should still appear in Table 1 or §5.3, not be dropped. Ideally run more seeds.

**D. Walker2d artefacts are not in `results/`.** Only `o2o_walker2d_medium/seed2` and the offline checkpoints are
tracked. The 5-seed Walker O2O and Q-switch runs shown on the poster need to be promoted, along with their configs (expert, BC
schedule, Q-switch knobs).

**E. Figure 1 source.** The schematic exists only as a raster in the poster. Find the source or redraw it in TikZ.
