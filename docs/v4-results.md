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

## 4B at earlier GRPO steps

Question: at 4B both GRPO arms ended below SFT after 150 steps. Is that overtraining? Added 2026-12-12 (follow-up A). No new training. The 4B runs' own Tunix checkpoints at steps 25, 50 and 100 were exported to lora.npz with `scripts/ckpt_to_lora.py`, which restores only the LoRA tensors and needs no base model. Exporting step 150 reproduces the end-of-run `out/lora.npz` bit for bit for e2-s0 and e3b-s0. The exported adapters were scored exactly like the step-150 ones: `kwtfs.eval.evaluate`, auto control, the same items and splits. Step 150 and SFT are the existing numbers above. All 10 runs have committed checkpoints at steps 25 and 50. At step 100, e3b-s3 has none, so its nearest committed step (75) stands in. Statistics come from `scripts/v4_steps.py`. "E3b − E2" is the paired bootstrap over questions of the seed-averaged accuracy, plus the exact one-sided permutation test over seeds, as above. "vs SFT" is the paired bootstrap of the seed-averaged arm against the single SFT adapter. Accuracy is the mean ± sd over 5 seeds, with mean generated tokens in brackets. Raw numbers are in `4B_grpo_steps` in [data/v4_results.json](data/v4_results.json). Completions are in `gs://tpu-builder1-kwtfs/v4/evalA/v4a-eval-4b-<arm>at<step>/out/`, except E3b at step 50, which is in `.../v4/evalA2/v4a2-eval-4b-e3bat50/out/`.

**test** (SFT 0.748, 45 tokens)

| step | E2 acc (tokens) | E3b acc (tokens) | E3b − E2 [95% CI] | perm. p (E3b > E2) | E2 − SFT [95% CI] | E3b − SFT [95% CI] |
|---|---|---|---|---|---|---|
| 25 | 0.833 ± 0.016 (69) | 0.834 ± 0.030 (72) | +0.001 [-0.011, +0.013] | 0.468 | +0.084 [+0.061, +0.109] | +0.085 [+0.059, +0.113] |
| 50 | 0.827 ± 0.020 (54) | 0.793 ± 0.024 (47) | -0.033 [-0.047, -0.019] | 0.976 | +0.078 [+0.054, +0.103] | +0.045 [+0.017, +0.074] |
| 100 | 0.682 ± 0.053 (25) | 0.647 ± 0.060 (26) | -0.035 [-0.053, -0.017] | 0.837 | -0.066 [-0.087, -0.045] | -0.101 [-0.127, -0.075] |
| 150 | 0.658 ± 0.051 (22) | 0.597 ± 0.052 (21) | -0.061 [-0.077, -0.045] | 0.952 | -0.090 [-0.112, -0.068] | -0.152 [-0.178, -0.124] |

**ood** (SFT 0.785, 46 tokens)

| step | E2 acc (tokens) | E3b acc (tokens) | E3b − E2 [95% CI] | perm. p (E3b > E2) | E2 − SFT [95% CI] | E3b − SFT [95% CI] |
|---|---|---|---|---|---|---|
| 25 | 0.744 ± 0.009 (69) | 0.730 ± 0.017 (77) | -0.013 [-0.030, +0.004] | 0.913 | -0.041 [-0.075, -0.007] | -0.054 [-0.091, -0.018] |
| 50 | 0.741 ± 0.022 (54) | 0.712 ± 0.018 (47) | -0.029 [-0.055, -0.005] | 0.968 | -0.044 [-0.075, -0.013] | -0.073 [-0.112, -0.034] |
| 100 | 0.708 ± 0.068 (29) | 0.625 ± 0.034 (28) | -0.083 [-0.105, -0.061] | 0.976 | -0.077 [-0.105, -0.050] | -0.160 [-0.197, -0.123] |
| 150 | 0.691 ± 0.074 (27) | 0.604 ± 0.014 (22) | -0.087 [-0.108, -0.067] | 0.984 | -0.094 [-0.122, -0.066] | -0.181 [-0.220, -0.144] |

**ood_hard** (SFT 0.711, 67 tokens)

| step | E2 acc (tokens) | E3b acc (tokens) | E3b − E2 [95% CI] | perm. p (E3b > E2) | E2 − SFT [95% CI] | E3b − SFT [95% CI] |
|---|---|---|---|---|---|---|
| 25 | 0.873 ± 0.023 (111) | 0.853 ± 0.049 (102) | -0.019 [-0.035, -0.002] | 0.730 | +0.161 [+0.114, +0.211] | +0.142 [+0.093, +0.194] |
| 50 | 0.866 ± 0.040 (84) | 0.765 ± 0.095 (65) | -0.102 [-0.129, -0.075] | 0.988 | +0.155 [+0.107, +0.206] | +0.053 [+0.002, +0.110] |
| 100 | 0.612 ± 0.077 (41) | 0.530 ± 0.077 (39) | -0.082 [-0.109, -0.054] | 0.944 | -0.099 [-0.138, -0.061] | -0.181 [-0.233, -0.129] |
| 150 | 0.590 ± 0.091 (37) | 0.503 ± 0.031 (29) | -0.087 [-0.110, -0.065] | 0.944 | -0.121 [-0.160, -0.083] | -0.208 [-0.259, -0.155] |

**test_v4** (SFT 0.763, 34 tokens)

| step | E2 acc (tokens) | E3b acc (tokens) | E3b − E2 [95% CI] | perm. p (E3b > E2) | E2 − SFT [95% CI] | E3b − SFT [95% CI] |
|---|---|---|---|---|---|---|
| 25 | 0.841 ± 0.009 (58) | 0.842 ± 0.019 (67) | +0.001 [-0.008, +0.010] | 0.484 | +0.077 [+0.060, +0.095] | +0.078 [+0.059, +0.097] |
| 50 | 0.828 ± 0.018 (47) | 0.788 ± 0.020 (43) | -0.039 [-0.050, -0.029] | 0.996 | +0.064 [+0.048, +0.081] | +0.025 [+0.006, +0.043] |
| 100 | 0.740 ± 0.034 (20) | 0.712 ± 0.035 (24) | -0.029 [-0.039, -0.018] | 0.889 | -0.023 [-0.041, -0.006] | -0.052 [-0.070, -0.034] |
| 150 | 0.734 ± 0.035 (19) | 0.695 ± 0.021 (20) | -0.039 [-0.049, -0.029] | 0.964 | -0.029 [-0.047, -0.012] | -0.068 [-0.088, -0.048] |

**ood_v4** (SFT 0.593, 11 tokens)

| step | E2 acc (tokens) | E3b acc (tokens) | E3b − E2 [95% CI] | perm. p (E3b > E2) | E2 − SFT [95% CI] | E3b − SFT [95% CI] |
|---|---|---|---|---|---|---|
| 25 | 0.654 ± 0.032 (67) | 0.671 ± 0.027 (90) | +0.017 [+0.003, +0.031] | 0.167 | +0.061 [+0.038, +0.083] | +0.078 [+0.053, +0.103] |
| 50 | 0.649 ± 0.033 (53) | 0.639 ± 0.019 (58) | -0.010 [-0.026, +0.005] | 0.734 | +0.056 [+0.036, +0.075] | +0.046 [+0.022, +0.069] |
| 100 | 0.574 ± 0.012 (13) | 0.603 ± 0.020 (25) | +0.029 [+0.015, +0.043] | 0.016 | -0.019 [-0.036, -0.003] | +0.009 [-0.010, +0.028] |
| 150 | 0.573 ± 0.010 (11) | 0.595 ± 0.021 (19) | +0.023 [+0.008, +0.037] | 0.036 | -0.021 [-0.038, -0.004] | +0.002 [-0.016, +0.019] |

Yes, it is overtraining, and the turn comes between steps 50 and 100.

- **Steps 25 and 50 beat SFT on four of five splits for both arms.** All 10 seeds beat SFT at step 25 on those four splits, and 38 of those 40 seed-split pairs still do at step 50. At step 25, E2 and E3b both reach .833 on v3 test against SFT's .748. Hard OOD rises from .711 to .873 for E2 and .853 for E3b. v4 test rises from .763 to .841, and v4 OOD from .593 to .654 and .671. The one exception is v3 OOD, where both arms are below SFT at every step: −4 to −5 points at step 25, rising to −9 and −18 at step 150.
- **By step 100 both arms are below SFT, and step 150 is lower still.** On v3 test, E2 goes .833 → .827 → .682 → .658 over steps 25, 50, 100 and 150, and E3b goes .834 → .793 → .647 → .597. Seed spread also grows from step 50 to step 100 (v3 test sd .02-.03 at steps 25 and 50, .05-.06 at steps 100 and 150).
- **The early gains cost tokens.** At step 25 the arms generate more than SFT, not less: 69-72 tokens on v3 test against SFT's 45, and 67-90 on v4 OOD against 11. Most answers start in cot mode (E2 48-94% across splits, E3b essentially 100%; SFT 0-43%). Between steps 50 and 100 the tokens fall to 13-41. E2 moves to the jev mode (v3 test: 80% cot at step 50, 27% at step 100). E3b still starts most answers in cot (70-100% at steps 100 and 150) but writes much shorter ones. Under both rewards, the accuracy loss goes together with the shorter answers.
- **E3b vs E2 by step.** At step 25 the arms are level on v3 test, v4 test and v3 OOD. On hard OOD E3b is 1.9 points behind, and on v4 OOD it is 1.7 points ahead, with a bootstrap interval that excludes zero but permutation p .17. From step 50 on E3b is behind E2 everywhere except v4 OOD: v3 test −3.3, −3.5 and −6.1 points at steps 50, 100 and 150. The v4 OOD advantage reported above (+2.3 at step 150) shows at steps 100 and 150 only, when E2 has collapsed to 11-13 tokens there.
- **Caveat on picking a step.** Steps 25 and 50 were not chosen in advance. Taking the best step from these test-split numbers would be optimistic, so a stopping step should be chosen on a validation split. Every seed at steps 25 and 50 beats SFT on v3 test, so the direction is not in doubt.

## What it shows

- **4B: RL lowers accuracy.** The SFT model under auto routing beats both GRPO arms on every split (v3 test .748 vs E2 .658 and E3b .597; v4 test .763 vs .734 and .695). Both arms roughly halve the tokens (v4 test 34 → 19), so 150 GRPO steps traded accuracy for brevity. E3b is below E2 on four of five splits; only v4 OOD favours E3b (+2.3 points, p = .036).
- **1.7B: RL roughly holds level.** E2 and E3b are within a few points of SFT. E3b beats E2 on v4 OOD (+3.9 points [+2.1, +5.7], p = .012, five seeds each) while using more tokens there (54 vs 16); elsewhere the difference is small and not significant.
- **8B: the regret reward helps, and E2 hurts.** With five seeds per arm, E3b beats E2 on every split. The difference is significant on v3 test (+10.3 points [+8.0, +12.7], p = .004), v3 OOD (+8.2 [+5.3, +11.3], p = .008) and v4 test (+6.1 [+4.6, +7.7], p = .004). On v3 test and v4 test every E3b seed is above every E2 seed. On hard OOD (+6.9, p = .060) and v4 OOD (+1.8, p = .079) the question-level CIs exclude zero but the seed-level test does not reach .05. E3b also beats SFT on both v4 splits (v4 test .780 vs .756; v4 OOD .643 vs .613), but not on the three v3 splits. E2 collapses towards very short answers (11-17 tokens) and is 4-17 points below SFT on every split except v4 OOD, where it is level (.626 vs .613). E3b keeps about SFT's token budget (29-45). E3b's seed spread is still large (hard OOD .509-.754, v3 test .690-.841), while E2's is tight.
- **Size matters for the sign of the effect:** E3b − E2 on v4 test is +0.3 points at 1.7B, −3.9 at 4B and +6.1 at 8B. Only at 8B does the regret reward beat the outcome-only reward broadly.
- **This does not replicate the published Qwen3-4B result** (README: on the same sealed v3 test, E3b 88.6% ± 0.3 vs E2 85.7% ± 3.2, p = .008; SFT 78.1%). Here on that test the v4-trained 4B gets SFT 74.8%, E2 65.8% ± 5.1, E3b 59.7% ± 5.2. Likely contributors, in order of how easy they are to test: (1) the probe now uses MiniLM features rather than Qwen3-4B hidden states, and on val_v4 it recovers only part of the oracle utility (4B: .839 vs .884), so the regret signal is noisier; (2) the v4 pool is cot-heavy at 4B (48% cot-clear, 14% fast-clear), so the regret reward pushes against a mix the policy already favours; (3) 150 GRPO steps tuned for v3 are too many for a stronger SFT start: at steps 25 and 50 both arms beat SFT on four of five splits (see "4B at earlier GRPO steps").
- **Forced cot is the most accurate control** at both sizes (e.g. 4B hard OOD .931), so routing, not capability, is where accuracy is lost under auto.

## Limitations

- Each arm has 5 seeds, so the seed-level permutation p cannot go below .004, and with E3b's spread at 8B the hard OOD and v4 OOD differences stay above .05. One 8B E3b seed (s1) was preempted six times and finished from its step-50 checkpoint on a recovery queue (Tunix checkpoint restore; init LoRA not reloaded, per commit f3c7d47).
- The v3 equivalence check (v4 profiles vs the stored v3 profiles) remains open: the v3 files are not visible to this project.
- v4 OOD is scored on a fixed 1,200-row sample of its 3,804 items to fit the evaluation budget.
- Probe features differ from v3 (see above), so E3b in v4 is not the same arm as E3b in v3.
