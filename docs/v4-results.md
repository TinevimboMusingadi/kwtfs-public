# v4 results: 1.7B, 4B and 8B (SFT, then GRPO E2 vs E3b; 5 seeds at 1.7B and 4B, 3 at 8B)

Written 2026-12-11 from `scripts/v3_results.py` (completions re-scored; exact one-sided permutation test over seeds; paired bootstrap over questions of the seed-averaged accuracy). Inputs: `gs://tpu-builder1-kwtfs/v4/eval/v4-eval-<size>-<arm>/out/<adapter>/` (completions and eval_<split>.json); raw tables in [data/v4_results.json](data/v4_results.json).

Setup: training pool from `kwtfs.data.select_v4` (15,000 items, 9,458 SFT / 5,542 RL); SFT 256 steps; GRPO 150 steps from the SFT LoRA (configs/grpo_4b.yaml, v5litepod-4). E2 = outcome-only reward; E3b = regret reward with cross-fitted probe utilities (MiniLM features). Eval items: the frozen v3 test (799), OOD (460) and hard OOD (350), v4 test (1,412) and a fixed hashed 1,200-row sample of v4 OOD (held-out sources and generators). Auto = the model picks its mode; SFT is also scored under forced cot.

## 1.7B

Auto-routing accuracy (RL: mean ± sd over 5 seeds) and mean generated tokens.

| split | SFT acc (tokens) | SFT forced cot | E2 acc (tokens) | E3b acc (tokens) | E3b − E2 [95% CI] | perm. p (E3b > E2) |
|---|---|---|---|---|---|---|
| test | 0.651 (48) | 0.791 | 0.657 ± 0.025 (43) | 0.671 ± 0.049 (44) | +0.014 [-0.002, +0.030] | 0.282 |
| ood | 0.583 (46) | 0.637 | 0.557 ± 0.037 (29) | 0.574 ± 0.032 (37) | +0.017 [-0.013, +0.047] | 0.226 |
| ood_hard | 0.474 (67) | 0.686 | 0.542 ± 0.103 (55) | 0.543 ± 0.065 (61) | +0.001 [-0.023, +0.025] | 0.496 |
| test_v4 | 0.667 (36) | 0.730 | 0.653 ± 0.022 (32) | 0.657 ± 0.031 (40) | +0.003 [-0.010, +0.017] | 0.441 |
| ood_v4 | 0.469 (13) | 0.521 | 0.475 ± 0.021 (16) | 0.513 ± 0.017 (54) | +0.039 [+0.021, +0.057] | 0.012 |

## 4B

Auto-routing accuracy (RL: mean ± sd over 5 seeds) and mean generated tokens.

| split | SFT acc (tokens) | SFT forced cot | E2 acc (tokens) | E3b acc (tokens) | E3b − E2 [95% CI] | perm. p (E3b > E2) |
|---|---|---|---|---|---|---|
| test | 0.748 (45) | 0.836 | 0.658 ± 0.051 (22) | 0.597 ± 0.052 (21) | -0.061 [-0.077, -0.045] | 0.952 |
| ood | 0.785 (46) | 0.741 | 0.691 ± 0.074 (27) | 0.604 ± 0.014 (22) | -0.087 [-0.108, -0.067] | 0.984 |
| ood_hard | 0.711 (67) | 0.931 | 0.590 ± 0.091 (37) | 0.503 ± 0.031 (29) | -0.087 [-0.110, -0.065] | 0.944 |
| test_v4 | 0.763 (34) | 0.851 | 0.734 ± 0.035 (19) | 0.695 ± 0.021 (20) | -0.039 [-0.049, -0.029] | 0.964 |
| ood_v4 | 0.593 (11) | 0.698 | 0.573 ± 0.010 (11) | 0.595 ± 0.021 (19) | +0.023 [+0.008, +0.037] | 0.036 |

## 8B

Auto-routing accuracy (RL: mean ± sd over 3 seeds) and mean generated tokens. With 3 seeds per arm the smallest possible one-sided permutation p is 0.05.

| split | SFT acc (tokens) | SFT forced cot | E2 acc (tokens) | E3b acc (tokens) | E3b − E2 [95% CI] | perm. p (E3b > E2) |
|---|---|---|---|---|---|---|
| test | 0.773 (33) | 0.891 | 0.663 ± 0.021 (16) | 0.762 ± 0.076 (34) | +0.099 [+0.075, +0.123] | 0.050 |
| ood | 0.680 (26) | 0.733 | 0.572 ± 0.019 (15) | 0.631 ± 0.054 (33) | +0.059 [+0.028, +0.091] | 0.100 |
| ood_hard | 0.694 (38) | 0.937 | 0.532 ± 0.011 (17) | 0.629 ± 0.123 (45) | +0.096 [+0.056, +0.136] | 0.200 |
| test_v4 | 0.756 (22) | 0.841 | 0.719 ± 0.003 (13) | 0.784 ± 0.043 (30) | +0.065 [+0.049, +0.081] | 0.050 |
| ood_v4 | 0.613 (11) | 0.720 | 0.625 ± 0.003 (11) | 0.646 ± 0.020 (33) | +0.022 [+0.006, +0.037] | 0.150 |

## What it shows

- **4B: RL lowers accuracy.** The SFT model under auto routing beats both GRPO arms on every split (v3 test .748 vs E2 .658 and E3b .597; v4 test .763 vs .734 and .695). Both arms roughly halve the tokens (v4 test 34 → 19), so 150 GRPO steps traded accuracy for brevity. E3b is below E2 on four of five splits; only v4 OOD favours E3b (+2.3 points, p = .036).
- **1.7B: RL roughly holds level.** E2 and E3b are within a few points of SFT. E3b beats E2 on v4 OOD (+3.9 points [+2.1, +5.7], p = .012, five seeds each) while using more tokens there (54 vs 16); elsewhere the difference is small and not significant.
- **8B: the regret reward helps, and E2 hurts.** E3b beats E2 on every split (v3 test +9.9 points [+7.5, +12.3], v4 test +6.5 [+4.9, +8.1], both at the 3-seed floor p = .05) and beats SFT on both v4 splits (v4 test .784 vs .756; v4 OOD .646 vs .613). E2 collapses towards very short answers (11-17 tokens) and loses 4-11 points to SFT; E3b keeps about SFT's token budget (30-46). E3b's seed spread is large (v3 test .690-.841), so more seeds would sharpen this.
- **Size matters for the sign of the effect:** E3b − E2 on v4 test is +0.3 points at 1.7B, −3.9 at 4B and +6.5 at 8B. Only at 8B does the regret reward beat the outcome-only reward broadly.
- **This does not replicate the published Qwen3-4B result** (README: on the same sealed v3 test, E3b 88.6% ± 0.3 vs E2 85.7% ± 3.2, p = .008; SFT 78.1%). Here on that test the v4-trained 4B gets SFT 74.8%, E2 65.8% ± 5.1, E3b 59.7% ± 5.2. Likely contributors, in order of how easy they are to test: (1) the probe now uses MiniLM features rather than Qwen3-4B hidden states, and on val_v4 it recovers only part of the oracle utility (4B: .839 vs .884), so the regret signal is noisier; (2) the v4 pool is cot-heavy at 4B (48% cot-clear, 14% fast-clear), so the regret reward pushes against a mix the policy already favours; (3) 150 GRPO steps tuned for v3 may be too many for a stronger SFT start.
- **Forced cot is the most accurate control** at both sizes (e.g. 4B hard OOD .931), so routing, not capability, is where accuracy is lost under auto.

## Limitations

- 8B has 3 seeds per arm, so p cannot go below .05. One 8B E3b seed (s1) was preempted six times and finished from its step-50 checkpoint on a recovery queue (Tunix checkpoint restore; init LoRA not reloaded, per commit f3c7d47).
- The v3 equivalence check (v4 profiles vs the stored v3 profiles) remains open: the v3 files are not visible to this project.
- v4 OOD is scored on a fixed 1,200-row sample of its 3,804 items to fit the evaluation budget.
- Probe features differ from v3 (see above), so E3b in v4 is not the same arm as E3b in v3.

## 4B with a hidden-state probe

Follow-up written 2026-12-12. It tests the first likely contributor listed under "What it shows": the probe features. Only the probe changes. The cross-fitted 4B probe is rebuilt on the feature v3 used: Qwen3-4B's final hidden state at the last token of the auto prompt (2,560 dimensions; base model, no LoRA). Everything else matches select_v4:
- the same 15,000 training items (SFT + RL);
- the same 5-fold, seed-0 cross-fitting;
- the same 543 val_v4 items for quality;
- the same probe code (`kwtfs.mode_value.fit`).

The 5,542 RL prompts get new utilities in `gs://tpu-builder1-kwtfs/v4/train/4B/rl_hidden.jsonl` (rl.jsonl is unchanged). 4B E3b is then retrained with 5 seeds from the same SFT LoRA and config. This is the new arm **e3bh**: runs `v4-rl-4b-e3bh-s0..s4`, evaluated like the other 4B arms. Code: `kwtfs/data/probe_hidden_v4.py`; queues `scripts/queues/v4c_*.queue`. The MiniLM branch of that script reproduces the utilities in rl.jsonl exactly, so the two probes differ only in their features.

### Probe quality

val_v4, 4B profiles, 543 items (jev only on the 404 multiple-choice items). Router utility = mean measured utility of the mode the probe ranks first. The oracle picks the best measured mode per item; always choosing cot scores .834.

| features | router utility | AUROC jev / direct / cot | Brier jev / direct / cot | ECE jev / direct / cot |
|---|---|---|---|---|
| MiniLM (v4 E3b) | .839 | .677 / .743 / .740 | .212 / .219 / .093 | .192 / .190 / .096 |
| Qwen3-4B hidden state (e3bh) | .840 | .759 / .805 / .867 | .182 / .182 / .071 | .155 / .150 / .076 |
| oracle | .884 | | | |

The hidden-state probe predicts each mode's correctness clearly better (cot AUROC .867 vs .740) and is better calibrated. Its routing, however, is no better: .840 vs .839, both barely above always-cot. On the RL prompts the two probes rank the same mode first on 79% of items. Their per-mode utilities correlate at only .65 to .78. So the reward signal changes noticeably even though routing quality on val_v4 does not.

### Results

Auto-routing accuracy (RL: mean ± sd over 5 seeds) and mean generated tokens. The SFT, E2 and E3b columns repeat the 4B table above.

| split | SFT acc (tokens) | E2 acc (tokens) | E3b acc (tokens) | e3bh acc (tokens) | e3bh − E2 [95% CI] | perm. p (e3bh > E2) | e3bh − E3b [95% CI] | perm. p (e3bh > E3b) |
|---|---|---|---|---|---|---|---|---|
| test | 0.748 (45) | 0.658 ± 0.051 (22) | 0.597 ± 0.052 (21) | 0.669 ± 0.062 (28) | +0.011 [-0.007, +0.028] | 0.393 | +0.072 [+0.058, +0.086] | 0.040 |
| ood | 0.785 (46) | 0.691 ± 0.074 (27) | 0.604 ± 0.014 (22) | 0.640 ± 0.054 (29) | -0.051 [-0.074, -0.029] | 0.901 | +0.036 [+0.017, +0.055] | 0.095 |
| ood_hard | 0.711 (67) | 0.590 ± 0.091 (37) | 0.503 ± 0.031 (29) | 0.547 ± 0.059 (42) | -0.043 [-0.067, -0.018] | 0.810 | +0.044 [+0.024, +0.065] | 0.087 |
| test_v4 | 0.763 (34) | 0.734 ± 0.035 (19) | 0.695 ± 0.021 (20) | 0.727 ± 0.027 (26) | -0.007 [-0.019, +0.005] | 0.659 | +0.032 [+0.021, +0.041] | 0.036 |
| ood_v4 | 0.593 (11) | 0.573 ± 0.010 (11) | 0.595 ± 0.021 (19) | 0.589 ± 0.041 (30) | +0.017 [+0.003, +0.030] | 0.222 | -0.006 [-0.019, +0.006] | 0.631 |

CIs are paired bootstraps over questions of the seed-averaged accuracy. p is the exact one-sided permutation test over the 5 + 5 seeds.

### What it shows

- **The hidden-state probe closes E3b's gap to E2 on both test sets and about half of it on the v3 OOD splits, but it does not beat E2.**
  - e3bh beats MiniLM E3b on four of five splits: +7.2 points on v3 test and +3.2 on v4 test, both p < .05.
  - Against E2 it is level on v3 test (+1.1 points, p = .39) and v4 test (−0.7, p = .66). It is behind on both v3 OOD splits (−5.1 and −4.3 points; the CIs exclude zero) and slightly ahead on v4 OOD (+1.7, p = .22).
  - The published 4B result (E3b 88.6% vs E2 85.7% on v3 test, p = .008) is still not reproduced. On that test e3bh gets 66.9% ± 6.2.
- **Every RL arm still trails SFT** under auto routing on four of five splits (v3 test SFT .748 vs e3bh .669). Only on v4 OOD are they level (.593 vs .589). The probe features were one contributor to the 4B gap but not the main one. The 150-step GRPO schedule and the cot-heavy 4B pool (the other two candidates listed above) remain untested.
- **e3bh routes almost everything to cot.**
  - It picks cot on 96-100% of questions on every split; MiniLM E3b picks cot on 70-93%, E2 on 1-32%.
  - Its answers are short, though: 26-42 tokens, against 83-130 for SFT under forced cot. Its accuracy is well below forced cot (v3 test .669 vs .836).
  - The regret reward pushed the policy to label nearly everything as cot while keeping the reasoning short. It did not learn to spend tokens where they help.
- **Seed spread is large** (v3 test .591-.732, sd .062), as for E2. So 5 seeds per arm cannot resolve differences of a point or two.
