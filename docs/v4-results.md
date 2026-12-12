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
- **Caveat on picking a step.** Steps 25 and 50 were not chosen in advance. Taking the best step from these test-split numbers would be optimistic, so a stopping step should be chosen on a validation split. Every seed at steps 25 and 50 beats SFT on v3 test, so the direction is not in doubt.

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

### Results

Pending: the validation runs are in progress.

## What it shows

- **4B: after 150 steps RL lowers accuracy, but that is overtraining.** At step 150 the SFT model under auto routing beats both GRPO arms on every split (v3 test .748 vs E2 .658 and E3b .597; v4 test .763 vs .734 and .695), and both arms roughly halve the tokens (v4 test 34 → 19). Earlier checkpoints of the same runs tell a different story: at step 25 both arms beat SFT on four of five splits (v3 test .833 and .834; v4 test .841 and .842), using more tokens than SFT, and the arms are level with each other. The collapse to short answers, and the loss of accuracy with it, happens between steps 50 and 100 (see "4B at earlier GRPO steps"). The stopping step was not chosen in advance, so it should be picked on a validation split before it is reported as a result.
- **1.7B: RL roughly holds level.** E2 and E3b are within a few points of SFT. E3b beats E2 on v4 OOD (+3.9 points [+2.1, +5.7], p = .012, five seeds each) while using more tokens there (54 vs 16); elsewhere the difference is small and not significant.
- **8B: the regret reward helps, and E2 hurts.** With five seeds per arm, E3b beats E2 on every split. The difference is significant on v3 test (+10.3 points [+8.0, +12.7], p = .004), v3 OOD (+8.2 [+5.3, +11.3], p = .008) and v4 test (+6.1 [+4.6, +7.7], p = .004). On v3 test and v4 test every E3b seed is above every E2 seed. On hard OOD (+6.9, p = .060) and v4 OOD (+1.8, p = .079) the question-level CIs exclude zero but the seed-level test does not reach .05. E3b also beats SFT on both v4 splits (v4 test .780 vs .756; v4 OOD .643 vs .613), but not on the three v3 splits. E2 collapses towards very short answers (11-17 tokens) and is 4-17 points below SFT on every split except v4 OOD, where it is level (.626 vs .613). E3b keeps about SFT's token budget (29-45). E3b's seed spread is still large (hard OOD .509-.754, v3 test .690-.841), while E2's is tight.
- **Size matters for the sign of the effect:** E3b − E2 on v4 test is +0.3 points at 1.7B, −3.9 at 4B and +6.1 at 8B. Only at 8B does the regret reward beat the outcome-only reward broadly.
- **This does not replicate the published Qwen3-4B result at 150 steps** (README: on the same sealed v3 test, E3b 88.6% ± 0.3 vs E2 85.7% ± 3.2, p = .008; SFT 78.1%). Here on that test the v4-trained 4B gets SFT 74.8%, E2 65.8% ± 5.1, E3b 59.7% ± 5.2 at step 150. Three explanations were named; two have now been tested. (1) Probe features: rebuilding the probe on Qwen3-4B hidden states (as in v3) predicts per-mode correctness much better but picks modes no better (router utility .840 vs .839, oracle .884). Retrained with it, E3b gains 3-7 points over the MiniLM E3b and draws level with E2, but does not beat it (see "4B with a hidden-state probe"). So the probe is a minor factor. (3) Training length: this is the main factor. At step 25 both arms reach about 83% on v3 test, close to the published numbers, though E3b does not lead E2 there. (2) The cot-heavy 4B pool (48% cot-clear, 14% fast-clear) remains untested and may explain why E3b has no edge over E2 at 4B.
- **Forced cot is the most accurate control** at every size (e.g. 4B hard OOD .931), so routing, not capability, is where accuracy is lost under auto.

## Limitations

- Each arm has 5 seeds, so the seed-level permutation p cannot go below .004, and with E3b's spread at 8B the hard OOD and v4 OOD differences stay above .05. One 8B E3b seed (s1) was preempted six times and finished from its step-50 checkpoint on a recovery queue (Tunix checkpoint restore; init LoRA not reloaded, per commit f3c7d47).
- The v3 equivalence check (v4 profiles vs the stored v3 profiles) remains open: the v3 files are not visible to this project.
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
