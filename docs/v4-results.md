# v4 results: 1.7B, 4B and 8B (SFT, then GRPO E2 vs E3b; 5 seeds per arm at every size)

Written 2026-12-11; 8B updated 2026-12-12 to 5 seeds per arm. From `scripts/v3_results.py` (completions re-scored; exact one-sided permutation test over seeds; paired bootstrap over questions of the seed-averaged accuracy). Inputs: `gs://tpu-builder1-kwtfs/v4/eval/v4-eval-<size>-<arm>/out/<adapter>/` (completions and eval_<split>.json), for 8B `gs://tpu-builder1-kwtfs/v4/eval8b/v4-eval-8b-<arm>/out/` (SFT, seeds 0-2) and `gs://tpu-builder1-kwtfs/v4/eval8b3/v4-eval-8b-<arm>-s<seed>/out/` (seeds 3 and 4); raw tables in [data/v4_results.json](data/v4_results.json).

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

Auto-routing accuracy (RL: mean ± sd over 5 seeds) and mean generated tokens. Seeds 3 and 4 of both arms were trained and evaluated on 2026-12-12 with the same commands as seeds 0-2 (scripts/queues/v4_train_8b_followup_b.queue, v4_eval_8b_s34.queue). With 5 seeds per arm the smallest possible one-sided permutation p is 1/252 = 0.004.

| split | SFT acc (tokens) | SFT forced cot | E2 acc (tokens) | E3b acc (tokens) | E3b − E2 [95% CI] | perm. p (E3b > E2) |
|---|---|---|---|---|---|---|
| test | 0.773 (33) | 0.891 | 0.655 ± 0.019 (15) | 0.759 ± 0.054 (33) | +0.103 [+0.080, +0.127] | 0.004 |
| ood | 0.680 (26) | 0.733 | 0.559 ± 0.023 (15) | 0.640 ± 0.040 (32) | +0.082 [+0.053, +0.113] | 0.008 |
| ood_hard | 0.694 (38) | 0.937 | 0.529 ± 0.011 (17) | 0.598 ± 0.097 (45) | +0.069 [+0.032, +0.107] | 0.060 |
| test_v4 | 0.756 (22) | 0.841 | 0.719 ± 0.002 (13) | 0.780 ± 0.032 (29) | +0.061 [+0.046, +0.077] | 0.004 |
| ood_v4 | 0.613 (11) | 0.720 | 0.626 ± 0.002 (11) | 0.643 ± 0.022 (29) | +0.018 [+0.004, +0.031] | 0.079 |

The two new E3b seeds land inside the range of the first three (v3 test .747 and .760; v4 test .765 and .782), and the two new E2 seeds are close to the first three (v3 test .638 and .648; v4 test .717 and .720). With five seeds the E3b mean moves by less than a point on the v4 splits and on v3 test, rises on OOD (.631 to .640) and falls on hard OOD (.629 to .598), where seed 0 (.754) is now clearly the outlier.

## What it shows

- **4B: RL lowers accuracy.** The SFT model under auto routing beats both GRPO arms on every split (v3 test .748 vs E2 .658 and E3b .597; v4 test .763 vs .734 and .695). Both arms roughly halve the tokens (v4 test 34 → 19), so 150 GRPO steps traded accuracy for brevity. E3b is below E2 on four of five splits; only v4 OOD favours E3b (+2.3 points, p = .036).
- **1.7B: RL roughly holds level.** E2 and E3b are within a few points of SFT. E3b beats E2 on v4 OOD (+3.9 points [+2.1, +5.7], p = .012, five seeds each) while using more tokens there (54 vs 16); elsewhere the difference is small and not significant.
- **8B: the regret reward helps, and E2 hurts.** With five seeds per arm, E3b beats E2 on every split. The difference is significant on v3 test (+10.3 points [+8.0, +12.7], p = .004), v3 OOD (+8.2 [+5.3, +11.3], p = .008) and v4 test (+6.1 [+4.6, +7.7], p = .004). On v3 test and v4 test every E3b seed is above every E2 seed. On hard OOD (+6.9, p = .060) and v4 OOD (+1.8, p = .079) the question-level CIs exclude zero but the seed-level test does not reach .05. E3b also beats SFT on both v4 splits (v4 test .780 vs .756; v4 OOD .643 vs .613), but not on the three v3 splits. E2 collapses towards very short answers (11-17 tokens) and is 4-17 points below SFT on every split except v4 OOD, where it is level (.626 vs .613). E3b keeps about SFT's token budget (29-45). E3b's seed spread is still large (hard OOD .509-.754, v3 test .690-.841), while E2's is tight.
- **Size matters for the sign of the effect:** E3b − E2 on v4 test is +0.3 points at 1.7B, −3.9 at 4B and +6.1 at 8B. Only at 8B does the regret reward beat the outcome-only reward broadly.
- **This does not replicate the published Qwen3-4B result** (README: on the same sealed v3 test, E3b 88.6% ± 0.3 vs E2 85.7% ± 3.2, p = .008; SFT 78.1%). Here on that test the v4-trained 4B gets SFT 74.8%, E2 65.8% ± 5.1, E3b 59.7% ± 5.2. Likely contributors, in order of how easy they are to test: (1) the probe now uses MiniLM features rather than Qwen3-4B hidden states, and on val_v4 it recovers only part of the oracle utility (4B: .839 vs .884), so the regret signal is noisier; (2) the v4 pool is cot-heavy at 4B (48% cot-clear, 14% fast-clear), so the regret reward pushes against a mix the policy already favours; (3) 150 GRPO steps tuned for v3 may be too many for a stronger SFT start.
- **Forced cot is the most accurate control** at both sizes (e.g. 4B hard OOD .931), so routing, not capability, is where accuracy is lost under auto.

## Limitations

- Each arm has 5 seeds, so the seed-level permutation p cannot go below .004, and with E3b's spread at 8B the hard OOD and v4 OOD differences stay above .05. One 8B E3b seed (s1) was preempted six times and finished from its step-50 checkpoint on a recovery queue (Tunix checkpoint restore; init LoRA not reloaded, per commit f3c7d47).
- The v3 equivalence check (v4 profiles vs the stored v3 profiles) remains open: the v3 files are not visible to this project.
- v4 OOD is scored on a fixed 1,200-row sample of its 3,804 items to fit the evaluation budget.
- Probe features differ from v3 (see above), so E3b in v4 is not the same arm as E3b in v3.
