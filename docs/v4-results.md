# v4 results: 1.7B, 4B and 8B (SFT, then GRPO E2 vs E3b; 5 seeds per arm at every size), with follow-ups on 4B training length and probe features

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
- **Caveat on picking a step.** Steps 25 and 50 were not chosen in advance. Taking the best step from these test-split numbers would be optimistic, so a stopping step should be chosen on a validation split. Every seed at steps 25 and 50 beats SFT on v3 test, so the direction is not in doubt. "Stopping step chosen on validation" below does this and picks step 25 for both arms.

## Stopping step chosen on validation

Added 2026-12-12 (research step R1). In "4B at earlier GRPO steps" steps 25 and 50 were picked by looking at test numbers, which is not a valid result. R1 picks the GRPO stopping step on a validation split, for every size and both arms, and only then reports test at that step. No new training.

### Protocol

Fixed and committed before any of the new evaluations ran. The test numbers for 4B at steps 25, 50, 100 and 150, and for every size at step 150, had already been seen; the rule below does not use them.

1. **Validation set.** val_v4: 543 items cut by `kwtfs.data.build_v4` from the deduplicated v4 pool, stratified by source (20 sources, 24-30 items each). They are not in the training pool (`train_pool.jsonl`, the SFT and RL items), and no training choice used them; they were only used to report probe quality. `kwtfs.data.val_r1` checks them against the training pool and against all five test splits (all of ood_v4, not just the 1,200-row sample): shared ids, exact copies, and near-copies under the MinHash rule `build_v4` used for the eval side (Jaccard >= 0.8 on question plus options, plus the stem-only pass). Three val_v4 items match and are dropped, leaving 540. Two are generated letter-count questions (such as how many times "e" appears in "pepper") asked open-ended in val_v4 and as multiple choice in the training pool or test_v4. The third is a QuaRTz item whose flipped twin is in test_v4. The frozen v3 val (299 items) matches nothing in training, the test splits or val_v4. Details: [data/r1_val_overlap.json](data/r1_val_overlap.json). The labelled files (format of `train/<size>/labelled.jsonl`, label measured on that size) are `gs://tpu-builder1-kwtfs/v4/r1/val/{1.7B,4B}/val_labelled.jsonl` and `.../v4/r1b/val/8B/val_labelled.jsonl`.
2. **Adapters.** Every GRPO run (2 arms x 5 seeds per size) at steps 25, 50, 75, 100, 125 and 150, exported from its Tunix checkpoints with `scripts/ckpt_to_lora.py`. Step 150 is the end-of-run `out/lora.npz` (the export of step 150 matches it bit for bit for 1.7B e2-s0 and 8B e3b-s1). Five checkpoints have no `commit_success.txt`. Each is stood in for by that seed's nearest committed step, the earlier one on a tie: 1.7B e2-s3 and e3b-s0 at step 100 use step 75; 1.7B e3b-s3 at step 75 uses step 50; 4B e2-s4 at step 75 uses step 50; 4B e3b-s3 at step 100 uses step 75. The SFT start (step 0) is scored too, as a reference point only.
3. **Validation runs.** Every adapter is scored with `kwtfs.eval.evaluate --controls auto` on val_v4 and on v3 val, and on nothing else. Queues: `scripts/queues/v4_r1_val.queue` (1.7B and 4B, spot v5litepod-1) and `scripts/queues/v4_r1b_val.queue` (8B, spot v6e-1).
4. **Rule.** For each size and arm the stopping step is the one with the highest mean val_v4 accuracy over the 5 seeds, under auto control. Ties go to the earlier step. Tokens play no part.
5. **Can val_v4 separate the steps?** For the chosen step and the runner-up, a paired bootstrap over the 540 val_v4 questions gives a 95% CI for the difference in seed-averaged accuracy. If it includes zero, val_v4 is too small to separate the two. The same rule is then applied to val_v4 plus v3 val (839 items, the largest clean held-out set), and that choice is final. Both are reported.
6. **Test.** The chosen-step adapters are scored on the five test splits (test ood ood_hard test_v4 ood_v4), auto control, reusing completions that already exist (4B at steps 25, 50, 100 and 150; every size at step 150). E3b vs E2 and each arm vs SFT are reported with the existing statistics: the exact one-sided permutation test over seeds and the paired bootstrap over questions of the seed-averaged accuracy (`scripts/v4_r1.py`, built on `scripts/v3_results.py`).
7. **Curves.** Mean val_v4 accuracy and tokens by step, per size and arm.

### Validation curves and chosen steps

Mean val_v4 accuracy ± sd over the 5 seeds, with mean generated tokens in brackets, and the seed-mean accuracy on val_v4 plus v3 val (839 items). The chosen step is in bold. Raw numbers are in `r1_stopping` in [data/v4_results.json](data/v4_results.json). Completions are in `gs://tpu-builder1-kwtfs/v4/r1/v4r1-val-*/out/` and `.../v4/r1b/v4r1b-val-*/out/`.

**1.7B** (SFT start: val_v4 0.674, 35 tokens; val_v4 + v3 val 0.663)

| step | E2 val_v4 acc (tokens) | E2 val_v4 + v3 val | E3b val_v4 acc (tokens) | E3b val_v4 + v3 val |
|---|---|---|---|---|
| 25 | **0.660 ± 0.058 (50)** | 0.674 | **0.711 ± 0.015 (79)** | 0.734 |
| 50 | 0.596 ± 0.017 (53) | 0.616 | 0.656 ± 0.065 (58) | 0.664 |
| 75 | 0.619 ± 0.044 (40) | 0.628 | 0.657 ± 0.037 (47) | 0.667 |
| 100 | 0.650 ± 0.034 (37) | 0.654 | 0.643 ± 0.047 (40) | 0.650 |
| 125 | 0.664 ± 0.027 (34) | 0.666 | 0.659 ± 0.036 (39) | 0.665 |
| 150 | 0.664 ± 0.026 (33) | 0.667 | 0.668 ± 0.037 (39) | 0.670 |

- E2: val_v4 best step 150, runner-up 125, difference +0.0 points [-0.7, +0.7]; not separated, so chosen on val_v4 + v3 val: step 25 (runner-up 150, +0.7 [-1.0, +2.5]). Chosen step: 25.
- E3b: val_v4 best step 25, runner-up 150, difference +4.3 points [+1.7, +7.0]. Chosen step: 25.

**4B** (SFT start: val_v4 0.778, 35 tokens; val_v4 + v3 val 0.772)

| step | E2 val_v4 acc (tokens) | E2 val_v4 + v3 val | E3b val_v4 acc (tokens) | E3b val_v4 + v3 val |
|---|---|---|---|---|
| 25 | **0.845 ± 0.015 (59)** | 0.846 | **0.842 ± 0.017 (69)** | 0.843 |
| 50 | 0.823 ± 0.020 (48) | 0.830 | 0.787 ± 0.021 (44) | 0.794 |
| 75 | 0.784 ± 0.033 (33) | 0.784 | 0.751 ± 0.009 (31) | 0.730 |
| 100 | 0.731 ± 0.029 (21) | 0.707 | 0.706 ± 0.033 (24) | 0.677 |
| 125 | 0.723 ± 0.025 (19) | 0.694 | 0.700 ± 0.026 (20) | 0.660 |
| 150 | 0.718 ± 0.028 (19) | 0.690 | 0.700 ± 0.022 (20) | 0.658 |

- E2: val_v4 best step 25, runner-up 50, difference +2.2 points [+0.8, +3.6]. Chosen step: 25.
- E3b: val_v4 best step 25, runner-up 50, difference +5.4 points [+3.0, +8.0]. Chosen step: 25.

**8B** (SFT start: val_v4 0.759, 22 tokens; val_v4 + v3 val 0.757)

| step | E2 val_v4 acc (tokens) | E2 val_v4 + v3 val | E3b val_v4 acc (tokens) | E3b val_v4 + v3 val |
|---|---|---|---|---|
| 25 | **0.770 ± 0.030 (31)** | 0.776 | **0.860 ± 0.008 (67)** | 0.872 |
| 50 | 0.745 ± 0.022 (18) | 0.737 | 0.848 ± 0.006 (53) | 0.855 |
| 75 | 0.737 ± 0.006 (13) | 0.709 | 0.833 ± 0.011 (37) | 0.827 |
| 100 | 0.744 ± 0.011 (13) | 0.713 | 0.818 ± 0.021 (32) | 0.805 |
| 125 | 0.740 ± 0.011 (13) | 0.706 | 0.813 ± 0.023 (30) | 0.796 |
| 150 | 0.741 ± 0.012 (13) | 0.708 | 0.806 ± 0.033 (29) | 0.787 |

- E2: val_v4 best step 25, runner-up 50, difference +2.5 points [+1.1, +3.9]. Chosen step: 25.
- E3b: val_v4 best step 25, runner-up 50, difference +1.2 points [-0.6, +3.0]; not separated, so chosen on val_v4 + v3 val: step 25 (runner-up 50, +1.7 [+0.4, +3.1]). Chosen step: 25.

The rule picks step 25 for both arms at every size. val_v4 separates step 25 from the runner-up for four of the six choices. It does not separate them for 1.7B E2, where steps 125 and 150 tie with step 25 to within a point, or for 8B E3b, where step 50 is 1.2 points behind. In both cases the fallback on val_v4 plus v3 val also picks step 25. For 1.7B E2 that choice is close to arbitrary: on the pooled set step 25 leads step 150 by 0.7 points, CI [-1.0, +2.5]. The 1.7B E2 curve is also not monotone. It drops from step 25 to step 50 and then climbs back to about the step-25 level by step 125. Every other curve is highest at step 25 and ends lower at step 150. At 4B the fall is steep (E2 .845 to .718, E3b .842 to .700). At 8B, E2 falls from .770 to about .74 by step 50 and then stays flat; E3b falls from .860 to .806. Tokens fall with accuracy everywhere. At step 25 every arm generates more tokens on val_v4 than its SFT start (8B E2: 31 against 22).

### Test at the chosen steps

Accuracy is mean ± sd over 5 seeds, with mean generated tokens in brackets. CIs are paired bootstraps over questions of the seed-averaged accuracy, in percentage points; p is the exact one-sided permutation test over the 5 + 5 seeds. The 4B rows repeat step 25 of "4B at earlier GRPO steps": the same completions, now chosen by the validation rule rather than by looking at test. The 1.7B step-25 completions are in `gs://tpu-builder1-kwtfs/v4/r1/v4r1-test-1p7b-*/out/` (queue `scripts/queues/v4_r1_test.queue`).

**1.7B**: E2 at step 25, E3b at step 25.

| split | SFT acc (tokens) | E2 acc (tokens) | E3b acc (tokens) | E3b − E2, points [95% CI] | perm. p (E3b > E2) | E2 − SFT, points [95% CI] | E3b − SFT, points [95% CI] |
|---|---|---|---|---|---|---|---|
| test | 0.651 (48) | 0.698 ± 0.078 (62) | 0.777 ± 0.011 (83) | +7.9 [+6.2, +9.5] | 0.016 | +4.8 [+2.1, +7.6] | +12.6 [+9.7, +15.7] |
| ood | 0.583 (46) | 0.600 ± 0.040 (49) | 0.635 ± 0.037 (86) | +3.5 [-0.3, +7.1] | 0.087 | +1.8 [-1.1, +4.7] | +5.3 [+0.7, +9.5] |
| ood_hard | 0.474 (67) | 0.602 ± 0.104 (85) | 0.732 ± 0.051 (118) | +13.0 [+10.0, +16.1] | 0.020 | +12.8 [+8.6, +17.0] | +25.8 [+21.0, +30.4] |
| test_v4 | 0.667 (36) | 0.678 ± 0.044 (49) | 0.732 ± 0.016 (78) | +5.4 [+4.2, +6.7] | 0.008 | +1.1 [-1.1, +3.2] | +6.4 [+4.2, +8.7] |
| ood_v4 | 0.469 (13) | 0.468 ± 0.055 (21) | 0.509 ± 0.012 (113) | +4.2 [+2.1, +6.3] | 0.075 | -0.1 [-2.6, +2.4] | +4.0 [+1.0, +7.0] |

**4B**: E2 at step 25, E3b at step 25.

| split | SFT acc (tokens) | E2 acc (tokens) | E3b acc (tokens) | E3b − E2, points [95% CI] | perm. p (E3b > E2) | E2 − SFT, points [95% CI] | E3b − SFT, points [95% CI] |
|---|---|---|---|---|---|---|---|
| test | 0.748 (45) | 0.833 ± 0.016 (69) | 0.834 ± 0.030 (72) | +0.1 [-1.1, +1.3] | 0.468 | +8.4 [+6.1, +10.9] | +8.5 [+5.9, +11.3] |
| ood | 0.785 (46) | 0.744 ± 0.009 (69) | 0.730 ± 0.017 (77) | -1.4 [-3.0, +0.4] | 0.913 | -4.1 [-7.5, -0.7] | -5.4 [-9.1, -1.8] |
| ood_hard | 0.711 (67) | 0.873 ± 0.023 (111) | 0.853 ± 0.049 (102) | -1.9 [-3.5, -0.2] | 0.730 | +16.1 [+11.4, +21.1] | +14.2 [+9.3, +19.4] |
| test_v4 | 0.763 (34) | 0.841 ± 0.009 (58) | 0.842 ± 0.019 (67) | +0.1 [-0.8, +1.0] | 0.484 | +7.7 [+6.0, +9.5] | +7.8 [+5.9, +9.7] |
| ood_v4 | 0.593 (11) | 0.654 ± 0.032 (67) | 0.671 ± 0.027 (90) | +1.7 [+0.3, +3.1] | 0.167 | +6.1 [+3.8, +8.2] | +7.8 [+5.3, +10.3] |

**8B**: E2 at step 25, E3b at step 25.

| split | SFT acc (tokens) | E2 acc (tokens) | E3b acc (tokens) | E3b − E2, points [95% CI] | perm. p (E3b > E2) | E2 − SFT, points [95% CI] | E3b − SFT, points [95% CI] |
|---|---|---|---|---|---|---|---|
| test | 0.773 (33) | 0.790 ± 0.049 (39) | 0.889 ± 0.008 (68) | +9.9 [+8.0, +11.9] | 0.004 | +1.6 [-0.2, +3.4] | +11.5 [+8.9, +14.2] |
| ood | 0.680 (26) | 0.679 ± 0.080 (37) | 0.744 ± 0.009 (71) | +6.5 [+3.9, +9.3] | 0.028 | -0.1 [-3.1, +2.8] | +6.4 [+2.3, +10.5] |
| ood_hard | 0.694 (38) | 0.766 ± 0.120 (54) | 0.945 ± 0.011 (98) | +17.8 [+14.7, +21.0] | 0.004 | +7.2 [+3.9, +10.7] | +25.0 [+20.1, +30.1] |
| test_v4 | 0.756 (22) | 0.775 ± 0.030 (30) | 0.837 ± 0.003 (65) | +6.2 [+4.6, +7.8] | 0.004 | +1.9 [+0.6, +3.1] | +8.1 [+6.1, +10.0] |
| ood_v4 | 0.613 (11) | 0.619 ± 0.033 (18) | 0.730 ± 0.009 (90) | +11.1 [+9.0, +13.2] | 0.004 | +0.5 [-1.0, +2.1] | +11.6 [+9.3, +14.0] |

The 8B step-25 completions are in `gs://tpu-builder1-kwtfs/v4/r1b/v4r1b-test-8b-*/out/` (queue `scripts/queues/v4_r1b_test.queue`, one adapter per spot v6e-1 job; all ten finished, several after preemptions).

## Steps before 25

Added 2026-12-14 (research step R2). In "Stopping step chosen on validation" the rule picked step 25, the earliest saved checkpoint, for both arms at every size, so an earlier step might be better. R2 reruns GRPO for a short schedule that saves a checkpoint every 5 steps and applies the R1 rule to steps 0 to 50.

In brief: stopping before step 25 does not help. On validation, steps 5 to 15 are below step 20 to 30 for every arm, and SFT is never chosen. The rule picks a step other than 25 for four of the six arms (E3b step 20 at 1.7B and 4B, E3b step 30 and E2 step 20 at 8B), but none of those choices is separated from step 25: the validation curves are flat between steps 20 and 30. On test the chosen steps give about what R1's step 25 gave. The R1 conclusions stand with three seeds: E3b beats E2 at 8B on four of five splits (p = 0.05, the smallest possible), and at 1.7B on v3 test, hard OOD and v4 test but not v3 OOD; at 4B the arms are level except on v4 OOD. The reruns turned out to be bit-for-bit copies of the original runs wherever a run was not interrupted after a checkpoint.

### Protocol

Fixed and committed before any R2 validation numbers came in. The R1 validation and test numbers at steps 25 to 150 had already been seen.

1. **Training.** Every GRPO run is repeated with the commands of the original runs (`scripts/queues/v4_train_1.queue` for 1.7B and 4B, `v4_train_8b.queue` and `v4_train_8b_followup_b.queue` for 8B): the same SFT LoRA, `rl.jsonl`, config, seeds (0 to 2, see item 8) and reward flags. Only three Tunix overrides are added: `rl_training_config.max_steps=50`, `rl_training_config.checkpointing_options.save_interval_steps=5` and `rl_training_config.checkpointing_options.max_to_keep=20`. The learning-rate schedule does not change, because the configs set `warmup_steps: 10` and `decay_steps: 150` explicitly, and Tunix fills these in from `max_steps` only when they are unset. The β anneal does not change either, because `kwtfs/rewards.py` counts it in scored completions (`KWT_ANNEAL_COMPLETIONS`, default 2880), not in steps. So steps 1 to 50 of a rerun follow the same schedule as steps 1 to 50 of the original run. Sampling on the TPU is not bit-for-bit reproducible, so a rerun is a new draw of the same recipe, not a copy. Runs are named `v4r2-rl-<size>-<arm>-s<seed>`, in `gs://tpu-builder1-kwtfs/v4/r2` (1.7B and 4B, queue `scripts/queues/v4_r2_train.queue`) and `.../v4/r2b` (8B, `v4_r2b_train.queue`), so no original run is touched.
2. **Adapters.** Steps 5, 10, 15, 20, 25, 30, 40 and 50 of every rerun, exported from the Tunix checkpoints with `scripts/ckpt_to_lora.py`. A step without `commit_success.txt` is stood in for by that seed's nearest committed step, the earlier one on a tie, as in R1. Step 0 is the SFT adapter.
3. **Validation runs.** Every adapter is scored with `kwtfs.eval.evaluate --controls auto` on val_v4 (540 items) and v3 val (299 items) only, with the labelled files R1 used (`gs://tpu-builder1-kwtfs/v4/r1/val/{1.7B,4B}/val_labelled.jsonl`, `.../v4/r1b/val/8B/val_labelled.jsonl`). The SFT adapter is not scored again: its R1 validation completions are reused.
4. **Rule (R1, unchanged).** For each size and arm, the candidates are steps 0 (SFT), 5, 10, 15, 20, 25, 30, 40 and 50 of the reruns. The stopping step is the one with the highest mean val_v4 accuracy over the seeds, under auto control. Ties go to the earlier step, so SFT wins a tie. Tokens play no part. For step 0 every seed is the same SFT adapter.
5. **Separation check (R1, unchanged).** For the chosen step and the runner-up, a paired bootstrap over the val_v4 questions gives a 95% CI for the difference in seed-averaged accuracy. If it includes zero, the same rule is applied to val_v4 plus v3 val (839 items), and that choice is final. Both are reported. If SFT is chosen, that is the result: GRPO at these settings does not beat the SFT start on validation.
6. **Reproducibility check.** Step 25 of the reruns is compared with step 25 of the original runs on val_v4 and v3 val (R1 numbers): the seed-mean accuracy of each and the per-seed differences. It is reported only and plays no part in the choice.
7. **Test.** The chosen-step adapters are scored on the five test splits (test ood ood_hard test_v4 ood_v4), auto control, and reported as in R1: E3b vs E2 and each arm vs SFT, with tokens, using `scripts/v4_r1.py test` (exact one-sided permutation test over seeds, paired bootstrap over questions of the seed-averaged accuracy). If the chosen step is 25 for an arm, the rerun's step-25 test numbers are shown next to R1's as a second reproducibility check. If SFT is chosen for an arm, its existing test numbers are used.
8. **Seeds.** Every size uses seeds 0 to 2. At five seeds the estimate for training, validation and test was above the compute caps (about $25 against $12 for 1.7B and 4B, and about $28 against $23 for 8B, at the watchdog's rates), so R2 runs three seeds per arm within a total cap of $35 ($17 for 1.7B and 4B, $23 for 8B). "Mean over the seeds" in the rule is the mean over these three. With three seeds the smallest possible one-sided permutation p for E3b vs E2 is 1/20 = 0.05. The reproducibility check compares the rerun seeds 0 to 2 with the same seeds of the original runs, and in the test comparison R1's numbers are shown both for all five seeds and for seeds 0 to 2.

### What ran, and deviations from the protocol

- **Training.** All 18 reruns (3 seeds x 2 arms x 3 sizes) finished 50 steps with committed checkpoints at every 5 steps. For every run the step-50 export matches its end-of-run `out/lora.npz` exactly. The 1.7B and 4B training orchestrator (`kwtfs-orch-r2`) hit its $12 watchdog cap with 10 of 12 runs done. The cap for v4/r2 was then raised to $21 (R2 total still inside $35), and the two missing runs (1.7B and 4B e2-s2, neither with a checkpoint yet) were rerun from step 0 on `kwtfs-orch-r2s2`.
- **Validation, E2 seed 2 at 1.7B and 4B.** Spot v5e was preempted often on 2026-12-14, and an evaluation job restarts from its first adapter after each preemption. To keep the paper on schedule, the two seed-2 E2 validation jobs were stopped once steps 5 to 20 (1.7B) and 5 to 25 (4B) were scored. Steps 25 and 50 of these runs are byte-identical to the R1 exports of the original runs (same MD5), so R1's validation completions are used for them. Steps 30 and 40 of E2 seed 2 were not scored at either size. In the curves below, E2 steps 30 and 40 are therefore the mean of seeds 0 and 1 only, and they enter the rule with the two seeds. Seed 2 cannot change the E2 choice at 4B: to put step 30 ahead of step 25 it would need 0.887 on val_v4, while its own step 25 scores 0.856 and its steps 5 to 25 rise steadily to that. At 1.7B, seed 2 would need 0.674 at step 30 (0.704 at step 40) to overtake step 25; its own steps 20, 25 and 50 score 0.650, 0.665 and 0.582, so a change is unlikely but cannot be ruled out.
- **Validation, 8B e3b-s2 step 50.** Its job ended (exit code 0) without writing step 50; the log stops just after the step-50 adapter was loaded, and a preempted VM of that job was left behind, so the likely cause is a preemption at that point, but this was not established. It was re-scored on its own before the 8B selection was final.
- **Test.** The E2 step-25 adapters at 1.7B and 4B are byte-identical to R1's, so R1's test completions are reused for them, and the two test jobs queued for them were cancelled. The first 1.7B E3b test job exited at once: its VM's copy of the inputs had no `labelled.jsonl`, although the file was in the run's input folder in GCS. It was rerun as `v4r2-test-1p7b-e3b-at20-s012b`, launched directly from the working machine. That machine restarted at about 00:16 UTC on 2026-12-15, while this job and the 4B E3b test job were still running and were being kept alive by its heartbeat. Both VMs were gone by 00:25, the 4B job after one adapter and the 1.7B job after two and a half. What was missing (4B e3b-s1 and s2 on all five splits, 1.7B e3b-s2 on test_v4 and ood_v4) was scored on a last orchestrator (`kwtfs-orch-r2t3`, queue `scripts/queues/v4_r2_test3.queue`), and the completions of all these jobs are pooled.
- **Seeds.** Every size uses seeds 0 to 2 (protocol item 8). With three seeds per arm the smallest one-sided permutation p for E3b vs E2 is 0.05.

### How the reruns compare with the original runs

The reruns reproduce the original runs bit for bit, except where a spot preemption interrupted a run after its first checkpoint. For 8B e2-s0 the logged reward, accuracy, length and mode shares of the first 24 steps are identical to the original run. The exported step-25 adapters have the same MD5 hash as R1's exports for every 1.7B and 4B run except 4B e3b-s0 and e3b-s1, and the same CRC32C for every 8B run checked except e3b-s2. On validation, step 25 of every other rerun gives exactly R1's accuracy on val_v4 and on v3 val. So the sanity check asked for in the plan ("close to R1, though not bit for bit") is stronger than expected: the training on TPU is deterministic for a given seed. It also means that the steps 5 to 20 measured here are the steps the original runs went through on their way to step 25.

The exceptions come from a flaw in resuming. Three E3b reruns were preempted after a checkpoint and resumed from it: 4B e3b-s0 from step 20, 4B e3b-s1 from step 5 and 8B e3b-s2 from step 20. Tunix restores the weights, the optimizer and the data position, but the β-anneal counter in `kwtfs/rewards.py` lives in the process and restarts at zero, so after the resume the regret term is weighted 0.5 again instead of continuing its decline (0.5 × (1 − completions/2880)). Steps after the resume point therefore follow a slightly different reward schedule from the original run (the original 8B e3b-s1 had the same flaw in R1). Those seeds were not rerun. They are marked † below, and the affected checkpoints are: 4B e3b-s0 steps 25 to 50, 4B e3b-s1 steps 10 to 50, 8B e3b-s2 steps 25 to 50. E2 runs are not affected, because their regret term is off. Every other interrupted run had no checkpoint yet and restarted from step 0, which reproduces the original exactly.

Step-25 validation accuracy, R1 run vs rerun (seeds 0, 1, 2):

| size | arm | val_v4 R1 (s0, s1, s2) | val_v4 rerun (s0, s1, s2) |
|---|---|---|---|
| 1.7B | E2 | 0.728, 0.661, 0.665 | 0.728, 0.661, 0.665 ‡ |
| 1.7B | E3b | 0.687, 0.726, 0.709 | 0.687, 0.726, 0.709 |
| 4B | E2 | 0.859, 0.828, 0.856 | 0.859, 0.828, 0.856 |
| 4B | E3b | 0.850, 0.854, 0.811 | 0.857 †, 0.869 †, 0.811 |
| 8B | E2 | 0.778, 0.756, 0.765 | 0.778, 0.756, 0.765 |
| 8B | E3b | 0.852, 0.856, 0.856 | 0.852, 0.856, 0.859 † |

† the rerun resumed from a checkpoint before step 25 (β anneal restarted); ‡ step 25 of this rerun was not scored on validation, because its adapter is byte-identical to R1's export, whose score is shown. Every rerun that was not interrupted after a checkpoint reproduces R1 exactly. The three that were differ from R1 by +0.7, +1.5 and +0.4 points on val_v4.

**Chosen steps after a resume point.** Two chosen-step adapters come from the affected part of a run. At 4B, E3b step 20 includes e3b-s1, which resumed from step 5. (e3b-s0 resumed from step 20 itself, so its step-20 checkpoint comes before the resume and is unaffected.) At 8B, E3b step 30 includes e3b-s2, which resumed from step 20. In both cases the affected seed is not an outlier on validation: 4B E3b step 20 scores 0.863, 0.863 and 0.846 for seeds 0, 1 and 2, and 8B E3b step 30 scores 0.857, 0.857 and 0.863. No 1.7B run resumed, and no E2 choice is affected.

### Validation curves and chosen steps

Mean val_v4 accuracy ± sd over seeds 0 to 2, with mean generated tokens in brackets, and the seed-mean accuracy on val_v4 plus v3 val (839 items). Step 0 is the SFT start, scored once and counted for every seed. The chosen step is in bold. ‡ marks E2 steps 30 and 40 at 1.7B and 4B, which are the mean of seeds 0 and 1 only (see "What ran, and deviations from the protocol"). Raw numbers are in `r2_early` in [data/v4_results.json](data/v4_results.json). Completions are in `gs://tpu-builder1-kwtfs/v4/r2/v4r2-val-*/out/` and `.../v4/r2b/v4r2-val-*/out/`; the SFT rows reuse R1's validation completions.

**1.7B** (SFT start: val_v4 0.674, 35 tokens; val_v4 + v3 val 0.663)

| step | E2 val_v4 acc (tokens) | E2 val_v4 + v3 val | E3b val_v4 acc (tokens) | E3b val_v4 + v3 val |
|---|---|---|---|---|
| 0 (SFT) | 0.674 ± 0.000 (35) | 0.663 | 0.674 ± 0.000 (35) | 0.663 |
| 5 | 0.672 ± 0.004 (38) | 0.668 | 0.676 ± 0.005 (39) | 0.669 |
| 10 | 0.668 ± 0.011 (40) | 0.663 | 0.700 ± 0.029 (48) | 0.698 |
| 15 | 0.652 ± 0.013 (42) | 0.657 | 0.701 ± 0.025 (61) | 0.724 |
| 20 | 0.678 ± 0.043 (48) | 0.689 | **0.712 ± 0.014 (70)** | 0.740 |
| 25 | **0.685 ± 0.037 (52)** | 0.700 | 0.707 ± 0.019 (78) | 0.733 |
| 30 | 0.690 ± 0.048 (53) ‡ | 0.703 ‡ | 0.705 ± 0.042 (78) | 0.726 |
| 40 | 0.675 ± 0.046 (60) ‡ | 0.687 ‡ | 0.675 ± 0.068 (66) | 0.690 |
| 50 | 0.599 ± 0.022 (55) | 0.615 | 0.652 ± 0.091 (57) | 0.655 |

- E2: val_v4 best step 25, runner-up 20, difference +0.7 points [-0.9, +2.2]; not separated, so chosen on val_v4 + v3 val: step 25 (runner-up 20, +1.2 [-0.0, +2.4]). Chosen step: 25.
- E3b: val_v4 best step 20, runner-up 25, difference +0.5 points [-1.0, +2.0]; not separated, so chosen on val_v4 + v3 val: step 20 (runner-up 25, +0.7 [-0.4, +1.9]). Chosen step: 20.

**4B** (SFT start: val_v4 0.778, 35 tokens; val_v4 + v3 val 0.772)

| step | E2 val_v4 acc (tokens) | E2 val_v4 + v3 val | E3b val_v4 acc (tokens) | E3b val_v4 + v3 val |
|---|---|---|---|---|
| 0 (SFT) | 0.778 ± 0.000 (35) | 0.772 | 0.778 ± 0.000 (35) | 0.772 |
| 5 | 0.773 ± 0.003 (35) | 0.762 | 0.771 ± 0.009 (36) | 0.762 |
| 10 | 0.765 ± 0.016 (38) | 0.747 | 0.833 ± 0.021 (59) | 0.830 |
| 15 | 0.799 ± 0.005 (48) | 0.786 | 0.854 ± 0.021 (76) | 0.853 |
| 20 | 0.821 ± 0.009 (56) | 0.821 | **0.857 ± 0.010 (78)** | 0.855 |
| 25 | **0.848 ± 0.017 (61)** | 0.846 | 0.846 ± 0.030 (74) | 0.843 |
| 30 | 0.828 ± 0.037 (53) ‡ | 0.829 ‡ | 0.824 ± 0.042 (69) | 0.826 |
| 40 | 0.817 ± 0.032 (49) ‡ | 0.821 ‡ | 0.806 ± 0.039 (57) | 0.812 |
| 50 | 0.828 ± 0.024 (49) | 0.833 | 0.805 ± 0.028 (48) | 0.812 |

- E2: val_v4 best step 25, runner-up 50, difference +1.9 points [+0.4, +3.5]. Chosen step: 25.
- E3b: val_v4 best step 20, runner-up 15, difference +0.4 points [-0.7, +1.5]; not separated, so chosen on val_v4 + v3 val: step 20 (runner-up 15, +0.2 [-0.7, +1.0]). Chosen step: 20.

**8B** (SFT start: val_v4 0.759, 22 tokens; val_v4 + v3 val 0.757)

| step | E2 val_v4 acc (tokens) | E2 val_v4 + v3 val | E3b val_v4 acc (tokens) | E3b val_v4 + v3 val |
|---|---|---|---|---|
| 0 (SFT) | 0.759 ± 0.000 (22) | 0.757 | 0.759 ± 0.000 (22) | 0.757 |
| 5 | 0.756 ± 0.004 (22) | 0.756 | 0.763 ± 0.003 (26) | 0.769 |
| 10 | 0.763 ± 0.004 (24) | 0.765 | 0.781 ± 0.006 (37) | 0.787 |
| 15 | 0.762 ± 0.017 (30) | 0.773 | 0.836 ± 0.002 (50) | 0.854 |
| 20 | **0.770 ± 0.009 (31)** | 0.775 | 0.845 ± 0.006 (57) | 0.863 |
| 25 | 0.766 ± 0.011 (30) | 0.771 | 0.856 ± 0.004 (65) | 0.868 |
| 30 | 0.765 ± 0.007 (28) | 0.775 | **0.859 ± 0.003 (67)** | 0.871 |
| 40 | 0.759 ± 0.010 (25) | 0.770 | 0.852 ± 0.004 (62) | 0.865 |
| 50 | 0.752 ± 0.028 (20) | 0.755 | 0.851 ± 0.004 (56) | 0.861 |

- E2: val_v4 best step 20, runner-up 25, difference +0.4 points [-0.4, +1.1]; not separated, so chosen on val_v4 + v3 val: step 20 (runner-up 30, -0.0 [-0.8, +0.8]). Chosen step: 20.
- E3b: val_v4 best step 30, runner-up 25, difference +0.4 points [-0.7, +1.5]; not separated, so chosen on val_v4 + v3 val: step 30 (runner-up 25, +0.2 [-0.6, +1.1]). Chosen step: 30.

The rule picks a step other than 25 for four of the six arms: E3b step 20 at 1.7B and at 4B, E3b step 30 at 8B, and E2 step 20 at 8B. It keeps step 25 for E2 at 1.7B and 4B. SFT (step 0) is never chosen. But none of the four changes is supported by the data. For five of the six choices val_v4 cannot separate the best step from the runner-up, and the pooled val_v4 + v3 val set cannot either: every one of those differences is under 1.3 points, with a CI that includes zero. Only 4B E2 is separated, and there step 25 is the choice. So the honest reading is that the validation curve is flat between steps 20 and 30 at every size, and step 25 is as good a stopping point as any step in that range.

The curves have the same shape at all three sizes. Step 5 is at the SFT start for every arm. E3b climbs from step 10 (1.7B 0.700, 4B 0.833, 8B 0.781) to its peak at step 20 or 30, while E2 stays near SFT until step 15 at 1.7B and 4B and then rises to its peak at step 25; at 8B, E2 never moves more than about a point from SFT (0.752 to 0.770 across all steps). After the peak accuracy falls again, steeply for E3b at 1.7B (0.712 at step 20 to 0.652 at step 50, with seed 0 down to 0.550) and gently elsewhere. Tokens rise with accuracy, so the gains come with longer answers, as R1 found at step 25. Stopping earlier than step 20 does not help any arm on validation.

### Test at the chosen steps

Accuracy is the mean ± sd over seeds 0 to 2, with mean generated tokens in brackets. CIs are paired bootstraps over questions of the seed-averaged accuracy, in percentage points. p is the exact one-sided permutation test over the 3 + 3 seeds, whose smallest possible value is 0.05. The E2 step-25 rows at 1.7B and 4B reuse R1's test completions (`.../v4/r1/v4r1-test-1p7b-e2-at25-s012/`, `.../v4/evalA/v4a-eval-4b-e2at25/`), because the adapters are byte-identical. New completions are in `gs://tpu-builder1-kwtfs/v4/r2/v4r2-test-*/out/` and `.../v4/r2b/v4r2-test-*/out/` (queues `scripts/queues/v4_r2_test*.queue` and `v4_r2b_test.queue`).

**1.7B**: E2 at step 25, E3b at step 20.

| split | SFT acc (tokens) | E2 acc (tokens) | E3b acc (tokens) | E3b − E2, points [95% CI] | perm. p (E3b > E2) | E2 − SFT, points [95% CI] | E3b − SFT, points [95% CI] |
|---|---|---|---|---|---|---|---|
| test | 0.651 (48) | 0.729 ± 0.066 (64) | 0.794 ± 0.004 (83) | +6.5 [+4.9, +8.1] | 0.050 | +7.8 [+5.3, +10.4] | +14.3 [+11.3, +17.4] |
| ood | 0.583 (46) | 0.615 ± 0.047 (50) | 0.583 ± 0.027 (72) | -3.2 [-5.8, -0.5] | 0.800 | +3.3 [+0.4, +6.2] | +0.1 [-3.5, +3.6] |
| ood_hard | 0.474 (67) | 0.661 ± 0.077 (97) | 0.747 ± 0.049 (123) | +8.6 [+5.6, +11.7] | 0.100 | +18.7 [+14.7, +22.7] | +27.2 [+22.4, +32.0] |
| test_v4 | 0.667 (36) | 0.702 ± 0.025 (51) | 0.727 ± 0.017 (69) | +2.5 [+1.3, +3.8] | 0.150 | +3.5 [+1.5, +5.5] | +6.0 [+3.8, +8.2] |
| ood_v4 | 0.469 (13) | 0.490 ± 0.053 (27) | 0.491 ± 0.010 (94) | +0.1 [-1.8, +2.0] | 0.450 | +2.1 [-0.3, +4.6] | +2.2 [-0.8, +5.2] |

**4B**: E2 at step 25, E3b at step 20 (seed 1 resumed from step 5, so its β anneal restarted; see above).

| split | SFT acc (tokens) | E2 acc (tokens) | E3b acc (tokens) | E3b − E2, points [95% CI] | perm. p (E3b > E2) | E2 − SFT, points [95% CI] | E3b − SFT, points [95% CI] |
|---|---|---|---|---|---|---|---|
| test | 0.748 (45) | 0.824 ± 0.015 (71) | 0.827 ± 0.030 (82) | +0.3 [-0.9, +1.6] | 0.450 | +7.5 [+5.1, +10.0] | +7.9 [+5.2, +10.6] |
| ood | 0.785 (46) | 0.744 ± 0.010 (69) | 0.738 ± 0.021 (85) | -0.7 [-2.5, +1.1] | 0.750 | -4.1 [-7.3, -0.7] | -4.7 [-8.1, -1.4] |
| ood_hard | 0.711 (67) | 0.873 ± 0.032 (107) | 0.857 ± 0.053 (120) | -1.6 [-3.4, +0.2] | 0.750 | +16.2 [+11.6, +21.1] | +14.6 [+9.7, +19.7] |
| test_v4 | 0.763 (34) | 0.835 ± 0.003 (60) | 0.845 ± 0.011 (77) | +1.1 [+0.1, +2.0] | 0.150 | +7.1 [+5.3, +8.9] | +8.2 [+6.2, +10.1] |
| ood_v4 | 0.593 (11) | 0.636 ± 0.028 (65) | 0.680 ± 0.019 (102) | +4.4 [+2.8, +6.0] | 0.100 | +4.2 [+1.8, +6.6] | +8.7 [+5.9, +11.3] |

**8B**: E2 at step 20, E3b at step 30 (seed 2 resumed from step 20).

| split | SFT acc (tokens) | E2 acc (tokens) | E3b acc (tokens) | E3b − E2, points [95% CI] | perm. p (E3b > E2) | E2 − SFT, points [95% CI] | E3b − SFT, points [95% CI] |
|---|---|---|---|---|---|---|---|
| test | 0.773 (33) | 0.788 ± 0.009 (40) | 0.889 ± 0.001 (67) | +10.1 [+7.8, +12.5] | 0.050 | +1.5 [-0.3, +3.2] | +11.5 [+8.8, +14.3] |
| ood | 0.680 (26) | 0.722 ± 0.044 (39) | 0.741 ± 0.017 (69) | +2.0 [-0.7, +4.6] | 0.300 | +4.1 [+1.4, +7.0] | +6.1 [+2.0, +10.3] |
| ood_hard | 0.694 (38) | 0.769 ± 0.047 (56) | 0.932 ± 0.008 (95) | +16.4 [+12.5, +20.5] | 0.050 | +7.4 [+4.6, +10.6] | +23.8 [+18.9, +29.2] |
| test_v4 | 0.756 (22) | 0.774 ± 0.010 (30) | 0.844 ± 0.003 (65) | +6.9 [+5.2, +8.7] | 0.050 | +1.8 [+0.4, +3.1] | +8.7 [+6.7, +10.7] |
| ood_v4 | 0.613 (11) | 0.608 ± 0.003 (13) | 0.741 ± 0.007 (88) | +13.3 [+11.0, +15.6] | 0.050 | -0.6 [-1.9, +0.8] | +12.8 [+10.3, +15.2] |

**Chosen step against R1's step 25, same seeds (0 to 2).** Mean test accuracy. For E2 at 1.7B and 4B the two rows are the same adapters.

| size | arm | step | test | ood | ood_hard | test_v4 | ood_v4 |
|---|---|---|---|---|---|---|---|
| 1.7B | E2 | chosen (25) | 0.729 | 0.615 | 0.661 | 0.702 | 0.490 |
| 1.7B | E2 | R1 step 25 | 0.729 | 0.615 | 0.661 | 0.702 | 0.490 |
| 1.7B | E3b | chosen (20) | 0.794 | 0.583 | 0.747 | 0.727 | 0.491 |
| 1.7B | E3b | R1 step 25 | 0.778 | 0.615 | 0.731 | 0.729 | 0.509 |
| 4B | E2 | chosen (25) | 0.824 | 0.744 | 0.873 | 0.835 | 0.636 |
| 4B | E2 | R1 step 25 | 0.824 | 0.744 | 0.873 | 0.835 | 0.636 |
| 4B | E3b | chosen (20) | 0.827 | 0.738 | 0.857 | 0.845 | 0.680 |
| 4B | E3b | R1 step 25 | 0.825 | 0.728 | 0.839 | 0.843 | 0.660 |
| 8B | E2 | chosen (20) | 0.788 | 0.722 | 0.769 | 0.774 | 0.608 |
| 8B | E2 | R1 step 25 | 0.790 | 0.712 | 0.776 | 0.777 | 0.607 |
| 8B | E3b | chosen (30) | 0.889 | 0.741 | 0.932 | 0.844 | 0.741 |
| 8B | E3b | R1 step 25 | 0.888 | 0.742 | 0.939 | 0.837 | 0.729 |

What it shows:

- **Stopping earlier than step 25 does not help.** Steps 5 to 15 are below the chosen steps on validation for every arm, and the chosen steps (20, 25 or 30) are not separated from step 25 on validation. On test, the four arms whose chosen step differs from 25 are within 2 points of R1's step 25 (same seeds) on 19 of their 20 splits. The exception is 1.7B E3b at step 20, which is 3.2 points lower on v3 OOD (and 1.8 lower on v4 OOD, but 1.6 higher on v3 test and hard OOD). 4B E3b at step 20 is 1.8 and 2.0 points higher on hard OOD and v4 OOD. None of these differences is large next to the spread between seeds.
- **E3b vs E2 at the chosen steps.** At 8B, E3b beats E2 on four of five splits with every E3b seed above every E2 seed (p = 0.05, the smallest possible with three seeds): +10.1 points on v3 test, +16.4 on hard OOD, +6.9 on v4 test and +13.3 on v4 OOD. On v3 OOD it is +2.0, CI [-0.7, +4.6]. At 1.7B, E3b is ahead on v3 test (+6.5, p = 0.05), hard OOD (+8.6) and v4 test (+2.5), level on v4 OOD (+0.1) and behind on v3 OOD (-3.2, CI [-5.8, -0.5]). At 4B the arms are level on v3 test, v3 OOD, hard OOD and v4 test (within 1.6 points), and E3b is ahead on v4 OOD (+4.4, CI [+2.8, +6.0], p = 0.10).
- **Each arm vs SFT.** At 8B, E3b is 6.1 to 23.8 points above SFT on every split; E2 is above SFT on v3 OOD (+4.1), hard OOD (+7.4) and v4 test (+1.8), +1.5 on v3 test with a CI that includes zero, and level on v4 OOD. At 1.7B, E3b is above SFT on v3 test (+14.3), hard OOD (+27.2) and v4 test (+6.0) and level on v3 OOD and v4 OOD; E2 is above on four splits and level on v4 OOD. At 4B both arms are 4 to 16 points above SFT on four splits and 4 to 5 points below it on v3 OOD, as in R1.
- **Tokens.** The chosen-step adapters generate more than SFT, and E3b more than E2, on every split, as at step 25 in R1 (for example 8B v4 OOD: SFT 11, E2 13, E3b 88).

## What it shows

The first bullet is R2. The next four use the stopping step chosen on validation in R1 (step 25 for both arms at every size; see "Stopping step chosen on validation"). The tables for 1.7B, 4B and 8B at the top of this document are at step 150, the end of the planned schedule.

- **Steps before 25 are not better (R2).** Rerunning GRPO with a checkpoint every 5 steps and three seeds per arm, steps 5 to 15 are below steps 20 to 30 on validation for every arm, SFT is never chosen, and steps 20, 25 and 30 cannot be told apart. At the chosen steps (20 to 30) test accuracy is about what step 25 gave. See "Steps before 25".
- **150 GRPO steps is too many at every size. The validation split picks step 25 for both arms at all three sizes.** On val_v4 every arm except 1.7B E2 is most accurate at step 25 and less accurate at step 150. 1.7B E2 dips at step 50 and recovers to about its step-25 level. The fall is largest at 4B (E2 .845 to .718, E3b .842 to .700). Generated tokens fall with accuracy. So the step-150 tables understate what GRPO does here, most of all at 4B.
- **At the validated step, the regret reward beats the outcome-only reward at 1.7B and 8B, but not at 4B.**
  - At 8B, E3b beats E2 on all five splits, with permutation p of .004 on four of them and .028 on v3 OOD: +9.9 points on v3 test, +6.5 on v3 OOD, +17.8 on hard OOD, +6.2 on v4 test and +11.1 on v4 OOD. Every E3b seed is above every E2 seed on all splits except v3 OOD.
  - At 1.7B, E3b beats E2 on v3 test (+7.9, p = .016), hard OOD (+13.0, p = .020) and v4 test (+5.4, p = .008). It is ahead on v3 OOD (+3.5) and v4 OOD (+4.2), but p is .09 and .08 there.
  - At 4B the two arms are level: +0.1 points on v3 test and v4 test. E3b is 1.9 points behind on hard OOD and 1.7 ahead on v4 OOD, neither significant across seeds.
  - On v4 test, E3b − E2 is +5.4 points at 1.7B, +0.1 at 4B and +6.2 at 8B.
- **At the validated step, E3b beats SFT on every split at 1.7B and 8B, and on four of five at 4B. E2 beats SFT clearly only at 4B.**
  - 8B: E3b is 6.4 to 25.0 points above SFT on every split, with every seed above SFT. Its accuracy is about that of SFT under forced cot (v3 test .889 vs .891, hard OOD .945 vs .937, v4 test .837 vs .841, v4 OOD .730 vs .720, v3 OOD .744 vs .733). E2 is level with SFT on v3 OOD and v4 OOD and slightly above it elsewhere (+1.6 to +7.2 points).
  - 1.7B: E3b is 4.0 to 25.8 points above SFT on every split. E2 is above SFT on v3 test (+4.8) and hard OOD (+12.8) and level on the other three.
  - 4B: both arms are 6 to 16 points above SFT on v3 test, hard OOD, v4 test and v4 OOD, and 4 to 5 points below it on v3 OOD.
- **The early gains cost tokens.** At step 25 every arm generates more than SFT under auto routing. E3b answers mostly in cot mode (78-100% of first modes) and uses 65-118 tokens against SFT's 11-67. E2 uses fewer tokens than E3b and starts in cot less often. At 8B and 1.7B, E3b's accuracy gain over E2 goes together with these longer answers.
- **At step 150 (the planned schedule), RL hurts at 4B, roughly holds level at 1.7B, and helps only with the regret reward at 8B.** These are the step-150 tables above. 4B: SFT beats both arms on every split (v3 test .748 vs E2 .658 and E3b .597). 1.7B: E2 and E3b are within a few points of SFT, and E3b beats E2 only on v4 OOD (+3.9, p = .012). 8B: E3b beats E2 on every split (v3 test +10.3, p = .004), E2 collapses to 11-17 tokens, and E3b beats SFT on the two v4 splits only. These step-150 results come from overtrained policies; the validated step-25 results above are the ones to use.
- **This still does not replicate the published Qwen3-4B result** (README: on the same sealed v3 test, E3b 88.6% ± 0.3 vs E2 85.7% ± 3.2, p = .008; SFT 78.1%). At the validated step the v4-trained 4B reaches close to the published accuracy (E2 83.3% ± 1.6, E3b 83.4% ± 3.0, SFT 74.8%), so training length was the main reason for the gap at step 150. But E3b does not lead E2 at 4B. The hidden-state probe (see "4B with a hidden-state probe", evaluated at step 150 only) was a minor factor. R3 ("4B with a fast-heavy RL pool") tested the cot-heavy 4B pool as the reason: with a third of the RL pool fast-clear, E3b beats E2 on hard OOD (+6.6) and v4 OOD (+5.0, p = .004 for both), though it still answers almost everything in cot.
- **Forced cot is the most accurate control for SFT** at every size (e.g. 4B hard OOD .931). So under auto routing, accuracy is lost in routing, not capability. At the validated step, 8B E3b closes that gap by routing nearly everything to cot.

## Limitations

- Each arm has 5 seeds, so the seed-level permutation p cannot go below .004, and with E3b's spread at 8B the hard OOD and v4 OOD differences stay above .05. One 8B E3b seed (s1) was preempted six times and finished from its step-50 checkpoint on a recovery queue (Tunix checkpoint restore; init LoRA not reloaded, per commit f3c7d47).
- The v3 equivalence check (v4 profiles vs the stored v3 profiles) remains open: the v3 files are not visible to this project.
- The stopping step is chosen from six saved checkpoints (25 to 150). Step 25 is the earliest, and it wins everywhere. R2 ("Steps before 25") tested steps 0 to 50 with three seeds per arm: no earlier step is better, and steps 20 to 30 are indistinguishable on validation. val_v4 (540 items) could not separate step 25 from the runner-up for 1.7B E2 and 8B E3b; the larger val_v4 + v3 val set was used there (see the protocol).
- v4 OOD is scored on a fixed 1,200-row sample of its 3,804 items to fit the evaluation budget.
- The main E3b arm uses MiniLM probe features, unlike v3, so it is not the same arm as E3b in v3. The e3bh arm (hidden-state probe) is the closer match.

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

## 4B with a fast-heavy RL pool

Added 2026-12-14 (research step R3). At the validated step (25) the regret reward E3b beats the outcome-only reward E2 at 1.7B and 8B, but at 4B the two are level. The leading untested explanation is the 4B RL pool. In `rl_4B.jsonl` only 13% of the prompts are fast-clear at 4B, meaning a fast mode (jev or direct) is clearly best: it has the best utility, beats the runner-up by at least 0.05, and the two halves of the samples agree. The figure is 36% at 1.7B and 22% at 8B; over the whole profiled pool it is 8% at 4B. So the regret reward has little room to teach fast routing at 4B. R3 rebuilds the 4B RL pool so that about a third of it is fast-clear at 4B, keeps everything else as it was, and retrains both arms.

### Protocol

Fixed and committed before any R3 validation numbers came in.

1. **Pool.** `kwtfs/data/r3_pool.py` builds 5,542 prompts, the same number as before, with 1,847 (a third) fast-clear at 4B under the select_v4 definition (`select_v4.item_stats` on the 4B profile, jev scored by the soft p_gold). The fast-clear items come from three sources, in this order: the fast-clear items already in `rl_4B.jsonl`; fast-clear pool items that select_v4 did not take; and new items from the procedural generators (`kwtfs/data/generators.py`), profiled at 4B for R3, with those whose winning fast mode is right on at least half the samples taken first. The rest of the pool is the non-fast items of `rl_4B.jsonl`, sampled by hashed id within source x class (cot-clear, contested) in proportion, so the non-fast part keeps its old mix. No SFT item enters the RL pool. Labels come from `labels.label` on the 4B profile, as before. Utilities come from the select_v4 procedure unchanged: MiniLM features, `mode_value.annotate` over the SFT items plus the RL items, 5 folds, seed 0. The build first reruns that procedure on the original SFT + RL items and checks that it reproduces the utilities in `rl_4B.jsonl`. The file is `gs://tpu-builder1-kwtfs/v4/r3/train/4B/rl.jsonl`; the mix is reported below.
2. **New generator items.** Only the generators build_v4 put in the pool (not the held-out gen-logicgrid and gen-tracking), at item indices above those build_v4 used, so every item is new. Two arms. The easy arm is the generators' own easy end (`build_v4.expected_mode == "fast"`), 40 items per generator. The yield arm is the knob settings (cells) with the highest fast-clear rate at 4B in the v4 pool profiles, up to 200 items each. The yield arm is needed because, in the v4 4B profiles, only about 1% of the easy-end pool items are fast-clear: at 4B cot is right on them too and its answer is short, so the modes tie. The candidates go through the build_v4 checks: `schema.problems_v4`, the 448-token prompt limit, MinHash against every evaluation and validation split (test, ood, ood_hard, test_v4, all of ood_v4, val_v4, v3 val) with `dedup.contaminated_mixed`, and near-duplicates of the v4 pool with `dedup.dedup`. Generated items are exempt from the semantic pass, as in build_v4. They are profiled at 4B with `kwtfs/data/profile_vllm.py` on one spot L4 (`scripts/gpu_profile_vm.sh`), as v4 was.
3. **Overlap check.** The final RL pool is checked against every evaluation and validation split with the val_r1 rule (shared ids, exact copies, MinHash near-copies with the stem-only pass). Any hit stops the build.
4. **Training.** 4B GRPO, E2 and E3b, seeds 0 to 4, with the 4B commands of `scripts/queues/v4_train_1.queue`: the same SFT LoRA (`gs://tpu-builder1-kwtfs/v4/tpu/v4-sft-4b/out/lora.npz`), config, seeds and reward flags. Only the RL file changes, plus the short schedule R2 uses: `rl_training_config.max_steps=50`, `rl_training_config.checkpointing_options.save_interval_steps=5` and `rl_training_config.checkpointing_options.max_to_keep=20`. The learning-rate schedule and the β anneal are unchanged (see "Steps before 25"), so steps 1 to 50 follow the original schedule. Runs `v4r3-rl-4b-{e2,e3b}-s{0..4}` in `gs://tpu-builder1-kwtfs/v4/r3`, queue `scripts/queues/v4_r3_train.queue`. The queue lines match R2's 4B lines except for the RL file and the run names. With batch size 4, 50 steps use the first 200 prompts of the pool in `kwtfs.tasks` order (hashed id), so the mix of those prompts is reported too.
5. **Adapters.** Steps 5, 10, 15, 20, 25, 30, 40 and 50 of every run, exported from the Tunix checkpoints with `scripts/ckpt_to_lora.py`. A step without `commit_success.txt` is stood in for by that seed's nearest committed step, the earlier one on a tie, as in R1.
6. **Validation runs.** Every adapter is scored with `kwtfs.eval.evaluate --controls auto` on val_v4 (540 items) and v3 val (299 items) only, with R1's labelled file `gs://tpu-builder1-kwtfs/v4/r1/val/4B/val_labelled.jsonl`. The SFT adapter is scored with them, as a reference only.
7. **Rule (R1, unchanged).** For each arm the stopping step is the one, among 5, 10, 15, 20, 25, 30, 40 and 50, with the highest mean val_v4 accuracy over the 5 seeds, under auto control. Ties go to the earlier step. Tokens play no part. For the chosen step and the runner-up, a paired bootstrap over the val_v4 questions gives a 95% CI for the difference in seed-averaged accuracy. If it includes zero, the same rule is applied to val_v4 plus v3 val (839 items), and that choice is final. Both are reported. Code: `scripts/v4_r1.py select --steps 5 10 15 20 25 30 40 50 --stand-in <json>`.
8. **Test.** The chosen-step adapters and the SFT adapter are scored on the five test splits (test ood ood_hard test_v4 ood_v4), auto control. E3b vs E2 and each arm vs SFT are reported with tokens and the share of each first mode, using `scripts/v4_r1.py test` (exact one-sided permutation test over seeds, paired bootstrap over questions of the seed-averaged accuracy). They are compared with the original-pool 4B results at the validated step ("Test at the chosen steps"). The question R3 answers: does E3b lead E2 at 4B when the pool has a third fast-clear items?

### The pool

Built 2026-12-14 (`docs/data/r3_pool.json`, candidates in `docs/data/r3_candidates.json`; sha256 of the RL file e5bad489…e75e74b). The 5,150 new generator items were profiled at 4B on one spot L4 (run `r3-4b`, 06:31-07:32 UTC, 1.7 items/s; profile in `gs://tpu-builder1-kwtfs/v4/r3/v4/profiles/r3-4b/4B/profile.jsonl`). In the easy arm 4 of 274 items (1.5%) came out fast-clear, which confirms the v4 profiles. In the yield arm 1,587 of 4,876 (33%) did, 1,111 of them with the winning fast mode right on at least half the samples.

The 1,847 fast-clear prompts are 733 from the old RL pool, 259 pool items select_v4 did not take, and 855 new generator items. All the new ones are "fast-solvable", because there were more of those than needed. Among the reused fast-clear items, the winning fast mode is right on at least half the samples for 60% (old RL) and 78% (unselected pool). The other 3,695 prompts are non-fast items of the old RL pool. Thirteen pool items that near-copy a val_v4 or test_v4 item were kept out; four of them had been in the old RL pool. The final pool has no shared ids, exact copies or near-copies with any evaluation or validation split. It has no same-answer near-duplicates within SFT + RL. Ten RL/SFT text matches remain (seven exact, three near, with different options or answers); all were already in the original split. Rerunning the select_v4 probe procedure on the original SFT + RL items reproduces the utilities in `rl_4B.jsonl` exactly (largest difference 0.0).

Mix at 4B, before (`rl_4B.jsonl`) and after (R3), for the whole pool and for the first 200 prompts in `kwtfs.tasks` order (the prompts 50 steps use):

| | fast-clear | cot-clear | contested | label jev / direct / cot | fast-clear jev / direct | open answer |
|---|---|---|---|---|---|---|
| before, all 5,542 | .132 | .484 | .383 | .250 / .218 / .532 | .028 / .104 | .368 |
| after, all 5,542 | .333 | .372 | .295 | .234 / .358 / .407 | .063 / .270 | .321 |
| before, first 200 | .105 | .525 | .370 | .195 / .230 / .575 | .015 / .090 | .365 |
| after, first 200 | .305 | .415 | .280 | .175 / .380 / .445 | .045 / .260 | .330 |

The first 200 prompts are 30.5% fast-clear (61 of 200), against 33.3% overall. That is within sampling noise of a third, and the order was not changed. Most of the new fast-clear items are direct-clear. Sources: gen-date rises from 4.0% to 12.8% of the pool and gen-arith from 1.6% to 6.6%. The others fall slightly (math 11.4% to 10.1%, gsm8k 10.6% to 8.6%, bev-decision 9.6% to 8.8%). Skills: date-arithmetic rises from 4.0% to 12.8%, and multi-step arithmetic stays at about 22%. The probe trained on the new mix routes val_v4 about as well as before (router utility .831 against .839; oracle .884). On the RL prompts it ranks a fast mode first more often: cot 74% against 84%, direct 16% against 6%.

### Training

All ten runs reached step 50 with every checkpoint (5 to 50) committed, so no stand-ins were needed. Exporting step 50 with `scripts/ckpt_to_lora.py` reproduces each run's end-of-run `out/lora.npz` exactly. Spot capacity for v5litepod-4 was scarce, and all runs ran in us-east1-c. Four runs (e2-s4, e3b-s0, e3b-s3, e3b-s4) lost earlier attempts, either to preemption or to the first orchestrator's $10.5 watchdog cap. None of those attempts had reached step 5, so no checkpoint existed, and the runs restarted from step 0 on a second orchestrator (`scripts/queues/v4_r3_train_b.queue`).

Every run's final job log shows one GRPO process logging all 50 steps. So no run resumed from a mid-run checkpoint. That matters for E3b, because the β anneal in `kwtfs/rewards.py` lives in the process and restarts on a resume (found in R2). No R3 seed is affected.

### Validation curves and chosen steps

Mean val_v4 accuracy ± sd over the 5 seeds, with mean generated tokens in brackets, the mean share of cot as the first mode on val_v4, and the seed-mean accuracy on val_v4 plus v3 val (839 items). The chosen step is in bold. SFT start: val_v4 0.778 (35 tokens, cot first on 27%), val_v4 + v3 val 0.772. Raw numbers are in `r3_pool.select` in [data/v4_results.json](data/v4_results.json) and in [data/r3_select_4B.json](data/r3_select_4B.json). Completions are in `gs://tpu-builder1-kwtfs/v4/r3/v4r3-val-4b-*/out/` (queue `scripts/queues/v4_r3_val.queue`).

| step | E2 val_v4 acc (tokens) | E2 cot first | E2 val_v4 + v3 val | E3b val_v4 acc (tokens) | E3b cot first | E3b val_v4 + v3 val |
|---|---|---|---|---|---|---|
| 5 | 0.776 ± 0.007 (35) | .27 | 0.764 | 0.777 ± 0.006 (36) | .28 | 0.768 |
| 10 | 0.787 ± 0.018 (39) | .33 | 0.778 | 0.812 ± 0.028 (47) | .42 | 0.807 |
| 15 | 0.804 ± 0.036 (46) | .44 | 0.800 | 0.852 ± 0.022 (66) | .73 | 0.856 |
| 20 | 0.832 ± 0.027 (57) | .64 | 0.838 | **0.857 ± 0.007 (79)** | .99 | 0.861 |
| 25 | **0.832 ± 0.019 (58)** | .70 | 0.840 | 0.857 ± 0.007 (75) | 1.00 | 0.856 |
| 30 | 0.824 ± 0.015 (54) | .69 | 0.834 | 0.854 ± 0.009 (68) | 1.00 | 0.853 |
| 40 | 0.816 ± 0.032 (51) | .78 | 0.826 | 0.840 ± 0.007 (58) | 1.00 | 0.847 |
| 50 | 0.795 ± 0.053 (41) | .72 | 0.800 | 0.804 ± 0.018 (48) | 1.00 | 0.815 |

- E2: on val_v4, steps 20 and 25 have the same seed-mean accuracy, so the tie rule picks 20. The difference is +0.0 points [-0.7, +0.7], so the two are not separated, and the choice falls to val_v4 + v3 val. There step 25 leads step 20 by +0.2 points [-0.4, +0.8]. Chosen step: 25. The choice between 20 and 25 is arbitrary in practice.
- E3b: on val_v4, step 20 leads step 25 by +0.1 points [-0.8, +0.9], not separated. On val_v4 + v3 val step 20 leads by +0.5 [-0.3, +1.2]. Chosen step: 20.

On val_v4, E3b is above E2 from step 10 on, by 2.5 points at step 20 and 2.5 at step 25. On the original pool (R1) the two arms were level at step 25 (E2 .845, E3b .842). Both R3 arms peak lower than the original-pool E2 on val_v4 (.832 and .857 against .845). From step 20 on, E3b picks cot as its first mode on 99-100% of val_v4 questions, despite the pool now being a third fast-clear. E2 picks cot on 64-78%.

### Test at the chosen steps

E2 is at step 25 and E3b at step 20. Each cell gives accuracy as the mean ± sd over 5 seeds, with mean generated tokens in brackets. CIs are paired bootstraps over questions of the seed-averaged accuracy, in percentage points. p is the exact one-sided permutation test over the 5 + 5 seeds; with five seeds per arm, its smallest possible value is 0.004. SFT was scored again with these runs and matches the original SFT numbers on every split. Raw numbers are in `r3_pool.test` in [data/v4_results.json](data/v4_results.json) and in [data/r3_test_4B.json](data/r3_test_4B.json). Completions are in `gs://tpu-builder1-kwtfs/v4/r3/v4r3-test-4b-*/out/` (queue `scripts/queues/v4_r3_test.queue`).

| split | SFT acc (tokens) | E2 acc (tokens) | E3b acc (tokens) | E3b − E2, points [95% CI] | perm. p (E3b > E2) | E2 − SFT, points [95% CI] | E3b − SFT, points [95% CI] |
|---|---|---|---|---|---|---|---|
| test | 0.748 (45) | 0.829 ± 0.017 (65) | 0.840 ± 0.006 (84) | +1.1 [+0.0, +2.3] | 0.135 | +8.1 [+5.6, +10.6] | +9.2 [+6.6, +12.0] |
| ood | 0.785 (46) | 0.767 ± 0.024 (61) | 0.744 ± 0.008 (86) | -2.3 [-4.5, -0.2] | 0.984 | -1.7 [-5.0, +1.7] | -4.0 [-7.8, -0.2] |
| ood_hard | 0.711 (67) | 0.829 ± 0.069 (94) | 0.895 ± 0.010 (123) | +6.6 [+4.4, +8.7] | 0.004 | +11.8 [+8.0, +15.9] | +18.3 [+13.7, +23.4] |
| test_v4 | 0.763 (34) | 0.844 ± 0.009 (56) | 0.854 ± 0.007 (78) | +1.0 [+0.1, +1.9] | 0.052 | +8.1 [+6.3, +9.8] | +9.0 [+7.1, +11.0] |
| ood_v4 | 0.593 (11) | 0.655 ± 0.032 (67) | 0.705 ± 0.007 (105) | +5.0 [+3.4, +6.5] | 0.004 | +6.2 [+3.8, +8.6] | +11.1 [+8.4, +13.9] |

Share of each first mode (jev / direct / cot), seed means:

| split | E2 | E3b |
|---|---|---|
| test | .25 / .00 / .75 | .01 / .00 / .99 |
| ood | .33 / .00 / .68 | .00 / .00 / 1.00 |
| ood_hard | .13 / .03 / .84 | .00 / .00 / 1.00 |
| test_v4 | .30 / .00 / .70 | .02 / .00 / .98 |
| ood_v4 | .37 / .04 / .59 | .03 / .00 / .97 |

**Comparison with the original pool** (4B at the validated step 25, from "Test at the chosen steps" above), as E3b − E2 in points:

| split | original pool: E2 / E3b | original pool E3b − E2 [CI], p | R3 pool: E2 / E3b | R3 pool E3b − E2 [CI], p |
|---|---|---|---|---|
| test | .833 / .834 | +0.1 [-1.1, +1.3], .468 | .829 / .840 | +1.1 [+0.0, +2.3], .135 |
| ood | .744 / .730 | -1.4 [-3.0, +0.4], .913 | .767 / .744 | -2.3 [-4.5, -0.2], .984 |
| ood_hard | .873 / .853 | -1.9 [-3.5, -0.2], .730 | .829 / .895 | +6.6 [+4.4, +8.7], .004 |
| test_v4 | .841 / .842 | +0.1 [-0.8, +1.0], .484 | .844 / .854 | +1.0 [+0.1, +1.9], .052 |
| ood_v4 | .654 / .671 | +1.7 [+0.3, +3.1], .167 | .655 / .705 | +5.0 [+3.4, +6.5], .004 |

The two pools were trained and selected under different schedules: 150-step runs with checkpoints every 25 steps for the original pool, and 50-step runs with checkpoints every 5 steps for R3. The learning-rate schedule is the same, so steps 1 to 50 follow the same recipe. R2 (steps before 25, original pool, same 5-step schedule) is the like-for-like comparison and should be read alongside this.

### What it shows

- **With a third of the RL pool fast-clear, the regret reward pulls ahead of the outcome-only reward at 4B on three of five splits.**
  - On hard OOD E3b leads E2 by 6.6 points, and on v4 OOD by 5.0 points. Both have p = .004: every E3b seed is above every E2 seed.
  - On v3 test and v4 test E3b is about one point ahead. The question CIs just exclude zero, but p is .14 and .05 across seeds.
  - On v3 OOD E3b is 2.3 points behind (p = .98).
  - On the original pool the two arms were level everywhere, with E3b behind on hard OOD (-1.9).
  - So the 4B result moves towards the 1.7B and 8B pattern. The gain is smaller than at 8B (+6 to +18 points there).
- **The gain does not come from fast routing.** At its chosen step, E3b answers in cot on 97-100% of questions, as it did on the original pool (99.9-100% at step 25). It generates more tokens than E2 (78-123 against 56-94) and more than the original-pool E3b (72-102). E2 keeps jev as its first mode on 13-37% of questions.
  - The fast-heavy pool did not teach E3b to pick fast modes at test time. On val_v4 its cot share passes 99% by step 20.
  - The edge over E2 is largest on the hard and OOD splits, where cot pays. It looks like the effect seen at 8B: the regret reward pushes the policy to reason more. It is not the routing the pool was built to teach.
- **E3b is also steadier across seeds.** Its sd is .006-.010 on every split, against .009-.069 for E2. On hard OOD, E2 seeds range from .726 to .880.
- **Both arms beat SFT on four of five splits.** E3b gains 9 to 18 points on v3 test, hard OOD, v4 test and v4 OOD. On v3 OOD both are below SFT, E3b by 4.0 points, as on the original pool.
- **Against the original pool at step 25:**
  - E3b is higher on hard OOD (+4.2 points), v4 OOD (+3.4), v4 test (+1.2) and v3 test (+0.6), and level on v3 OOD (+1.4).
  - E2 is about the same, except hard OOD (-4.4) and v3 OOD (+2.3). E2's hard-OOD spread is large, so that difference is uncertain.
  - The two pools' runs come from separate training campaigns and were selected at different steps (R3 picks E3b at step 20), so these cross-pool differences carry no seed-level test.
- **Caveats.**
  - The chosen steps are close calls. val_v4 separated neither arm's top two steps, and for E2 steps 20 and 25 tie exactly.
  - Most of the added fast-clear items are generated date and arithmetic items (gen-date rises from 4% to 13% of the pool). This changes the skill mix as well as the label mix, so a skill effect cannot be ruled out.
  - At 50 steps only the first 200 prompts are used (30.5% fast-clear).
