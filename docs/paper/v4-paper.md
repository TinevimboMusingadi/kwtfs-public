---
title: "Knowing When to Think Fast or Slow: a Regret Reward for Mode Routing Across Model Scale"
author: "Tinevimbo Musingadi"
date: "Draft, December 2026"
---

**Status: draft for the author's review. Not published.** The numbers come from `docs/v4-results.md` and `docs/data/v4_results.json` in this repository. Places marked [TODO] need the author's input. The related-work section needs references checked and added by hand.

## Abstract

A language model that can answer in a single forward pass, in a few words, or after step-by-step reasoning should choose among these per question: reasoning helps on some questions and only costs tokens on others. We train Qwen3 models at 1.7B, 4B and 8B parameters to make this choice. The labels come from measuring each model in every mode (capability profiling). Training is a short supervised warm start followed by GRPO, and we compare two rewards: an outcome-only reward (E2) and a regret reward (E3b), which also scores the chosen mode against a probe's estimate of the best mode for that question. Every arm has five seeds, and the GRPO stopping step is chosen on a held-out validation split before test results are read.

The validation split picks an early stopping point (step 25 of a planned 150) for both rewards at every size. Training to step 150 overtrains: accuracy and answer length fall together, most at 4B. At the validated step the regret reward beats the outcome-only reward at 8B on all five test sets, for example +9.9 points on the v3 test set (88.9% vs 79.0%) and +17.8 points on a hard out-of-domain set (94.5% vs 76.6%), with p = .004 for both from an exact permutation test over seeds. It also beats it at 1.7B on three of five test sets, but not at 4B, where the two rewards are level. At 1.7B and 8B the regret-reward models beat supervised fine-tuning alone on every test set. At 8B the regret-reward model matches the accuracy of the fine-tuned model forced to always reason, while still choosing its own mode. These gains come with longer answers than supervised fine-tuning alone. The whole study, including profiling four model sizes on about 40,000 questions, cost about US$98 on spot accelerators.

## 1. Introduction

Reasoning before answering improves accuracy on many questions, and costs tokens and latency on all of them. For many questions a model already knows the answer and reasoning adds nothing. A model that routes each question to the cheapest mode that is good enough can keep most of the accuracy of always reasoning and spend fewer tokens.

The earlier version of this project (v3; see the [project write-up](https://tinevimbomusingadi.github.io/kwtfs-blog/)) showed this for one model, Qwen3-4B. There, GRPO with a regret reward reached 88.6% ± 0.3 on a sealed test split, against 85.7% ± 3.2 for an outcome-only reward (p = .008), and its seed-to-seed spread was twelve times smaller.

This paper asks whether that result holds across model scale, on a larger and more varied corpus, and under a stricter protocol. The contributions are:

1. **A rebuilt corpus and profiling at four sizes.** 40,504 questions from more than 20 public sources and procedural generators, profiled in every mode at 0.6B, 1.7B, 4B and 8B (Section 3).
2. **A scaling study of the regret reward** at 1.7B, 4B and 8B with five seeds per arm (Section 5).
3. **Validation-chosen stopping.** The planned GRPO schedule overtrains at every size. A stopping step chosen on validation, fixed before test results are read, changes the conclusions substantially, most of all at 4B (Section 5.1).
4. **Two ablations at 4B**: training length, and the features the regret probe uses (Section 6).

## 2. Modes and task format

The model writes its mode as a tag, and the runtime executes it natively:

- **jev** (one-step decision): the runtime reads the option-letter logits and generates nothing. This mode exists only for questions with lettered options.
- **direct** (short answer): at most 48 generated tokens.
- **cot** (reasoning): at most 256 tokens. A reasoning segment may hand off to a one-step decision once it is ready.

The system prompt carries a control, `Mode: auto|jev|direct|cot`. Under a forced control the first mode must match it, and under `auto` the model chooses. Completions also carry a genre tag. Parsing and grading are strict and exact.

The quantity to maximise is the utility U = p − λt, where p is accuracy, t is generated tokens and λ = 0.0005, so 100 tokens cost 5 accuracy points. The best mode for a question is the argmax of U over its feasible modes.

## 3. Data

### 3.1 Corpus

The v4 corpus keeps the v3 sources (a decision dataset, GSM8K, AQuA-RAT, ARC, OpenBookQA, CommonsenseQA and the v3 procedural genres). It adds SVAMP, MAWPS, MATH (levels 1-3, numeric answers), StrategyQA, BoolQ, PIQA, Social IQa, WinoGrande, HellaSwag, QuaRTz, LogiQA, ProofWriter, FOLIO, SciQ and NumGLUE, plus new procedural generators with exact answers. Only train splits enter the pool.

Near-duplicates are removed with MinHash, and a semantic pass removes paraphrases that cross the line between training and evaluation. The v3 test, validation, out-of-domain and hard out-of-domain sets are rebuilt exactly with the v3 code and frozen, so v4 models can be scored on the same sealed v3 test set.

A language model (Gemini) audited the answer keys of 29,787 non-procedural items. It solved each item twice, and any item where both solutions disagreed with the key went to adjudication. The author triaged the pilot by hand and checked a sample of the full run. Keys were fixed or items dropped according to a written policy. The model never set a mode label.

### 3.2 Capability profiling

Every item is run in every feasible mode at all four sizes (0.6B, 1.7B, 4B, 8B), using vLLM on spot L4 GPUs:

- **jev:** the full letter distribution, giving a soft probability of the correct letter;
- **direct and cot:** four samples each at temperature 0.7;
- **top-ups:** eight more samples when the estimates are unclear.

| size | jev / direct / cot accuracy | cot tokens | fast-clear / cot-clear / ambiguous |
|---|---|---|---|
| 0.6B | .474 / .342 / .539 | 89 | .369 / .359 / .272 |
| 1.7B | .594 / .489 / .693 | 107 | .198 / .300 / .502 |
| 4B | .673 / .567 / .818 | 89 | .077 / .337 / .585 |
| 8B | .697 / .612 / .816 | 93 | .121 / .296 / .583 |

Two things stand out:

- **Labels depend on model size.** The best mode changes between sizes for 75% of items, and for 30% the change is clear.
- **Fewer questions favour a fast mode as models grow.** Items where a fast mode is clearly best fall from 37% at 0.6B to 8-12% at 4B and 8B, because larger models answer the easy items correctly in every mode. As a result, the 4B and 8B training pools lean towards reasoning.

### 3.3 Training pool and evaluation sets

The training pool has 15,000 items, split by hashed id into 9,458 for supervised fine-tuning (SFT) and 5,542 for RL. It is selected from three groups:

- **fast** (3,384): items where a fast mode is clearly best;
- **cot** (5,000): items where reasoning is clearly best;
- **flip** (6,616): items whose label changes with model size.

Selection is stratified by source and skill, with caps on any one source and on ties. There were too few items where a fast mode is clearly best: the pool is 1,616 short of its target of 5,000.

Evaluation uses five sets: the frozen v3 test (799), v3 out-of-domain (460), v3 hard out-of-domain (350), v4 test (1,412), and a fixed 1,200-item sample of v4 out-of-domain (3,804; held-out sources and generators).

Stopping-step selection uses the v4 validation set, val_v4. It has 540 items after removing three that matched training or test items. It was checked against the training pool and all test sets for shared ids, exact copies and near-copies. When val_v4 alone cannot separate two steps, the frozen v3 validation set (299 items) is added.

## 4. Training

**Probe.** A cross-fitted probe (5 folds over the SFT and RL items) predicts each mode's correctness and token count for a question. From these it gives a utility per mode. In the main v4 runs the probe uses MiniLM sentence embeddings of the question and options. In v3 it used the model's own hidden state; Section 6.2 tests that difference.

**SFT.** A LoRA adapter (rank 16, alpha 32, all attention and MLP projections) is trained on self-distilled completions under forced and automatic controls. This teaches the tag format, obedience to forced modes, and routing by label.

**GRPO.** GRPO (Tunix, JAX) starts from the SFT adapter with the same LoRA shape:

- 150 steps, 4 prompts per step and 8 rollouts per prompt;
- a maximum prompt length of 448 tokens;
- 30% of RL prompts carry a forced control.

The two rewards differ in one term:

- **E2 (outcome-only):** correctness plus format and forced-mode obedience.
- **E3b (regret):** E2 plus −β(U* − U_chosen). Here U* is the probe's best utility for the question, and U_chosen is the utility of the mode the model chose. β = 0.5 is annealed to zero over the first 60% of training (step 90 of 150), so the regret term is at full weight early in training.

**Hardware.** 1.7B and 4B GRPO ran on spot TPU v5e (v5litepod-4), and 8B on spot TPU v6e-4. SFT and evaluation ran on single chips. Every VM deleted itself at the end of its job, on a stall, or at a deadline. Tunix checkpoints were saved every 25 steps, which made the stopping-step analysis possible without retraining.

**Seeds and statistics.** Each RL arm has five seeds, and the SFT model is one run per size. For E3b against E2 we report:

- the difference in seed-averaged accuracy, with a 95% paired bootstrap CI over questions;
- an exact one-sided permutation test over the 5 + 5 seeds. With five seeds per arm its smallest possible p is 1/252 ≈ .004.

### 4.1 Stopping-step protocol

The protocol was written and committed before any of the validation or new test evaluations ran:

1. Export every run's checkpoint at steps 25, 50, 75, 100, 125 and 150.
2. Score each checkpoint under automatic control on the validation set only.
3. For each size and reward, choose the step with the highest mean val_v4 accuracy over the five seeds. Ties go to the earlier step, and tokens play no part.
4. If a 95% paired bootstrap CI shows val_v4 cannot separate the chosen step from the runner-up, apply the same rule to val_v4 plus v3 validation (839 items). That choice is final.
5. Score only the chosen checkpoints on the test sets.

Some test numbers had already been seen: 4B at steps 25 to 150, and every size at step 150. The rule does not use them.

## 5. Results

### 5.1 The planned schedule overtrains, and validation picks step 25

Mean val_v4 accuracy over five seeds, with mean generated tokens in brackets:

| size | reward | step 25 | step 50 | step 100 | step 150 | SFT start |
|---|---|---|---|---|---|---|
| 1.7B | E2 | **.660** (50) | .596 (53) | .650 (37) | .664 (33) | .674 (35) |
| 1.7B | E3b | **.711** (79) | .656 (58) | .643 (40) | .668 (39) | .674 (35) |
| 4B | E2 | **.845** (59) | .823 (48) | .731 (21) | .718 (19) | .778 (35) |
| 4B | E3b | **.842** (69) | .787 (44) | .706 (24) | .700 (20) | .778 (35) |
| 8B | E2 | **.770** (31) | .745 (18) | .744 (13) | .741 (13) | .759 (22) |
| 8B | E3b | **.860** (67) | .848 (53) | .818 (32) | .806 (29) | .759 (22) |

The rule picks step 25 for both rewards at every size. In four of the six cases val_v4 alone separates step 25 from the runner-up. For 1.7B E2 and 8B E3b it cannot, and the pooled validation set also picks step 25. For 1.7B E2 the choice is close to a tie: step 25 leads step 150 by 0.7 points, CI [−1.0, +2.5].

Accuracy falls after step 25 almost everywhere, and generated tokens fall with it. The fall is steepest at 4B, where both rewards end well below their SFT starting point. The 1.7B E2 curve is the exception: it dips at step 50 and recovers.

### 5.2 Main result: test accuracy at the validated step

Accuracy under automatic routing, mean ± sd over five seeds (SFT is one run). The difference column is E3b − E2 in points, with a 95% CI and the permutation p.

**8B**

| test set | SFT | E2 | E3b | E3b − E2 | p |
|---|---|---|---|---|---|
| v3 test | .773 | .790 ± .049 | **.889 ± .008** | +9.9 [+8.0, +11.9] | .004 |
| v3 out-of-domain | .680 | .679 ± .080 | **.744 ± .009** | +6.5 [+3.9, +9.3] | .028 |
| v3 hard out-of-domain | .694 | .766 ± .120 | **.945 ± .011** | +17.8 [+14.7, +21.0] | .004 |
| v4 test | .756 | .775 ± .030 | **.837 ± .003** | +6.2 [+4.6, +7.8] | .004 |
| v4 out-of-domain | .613 | .619 ± .033 | **.730 ± .009** | +11.1 [+9.0, +13.2] | .004 |

**1.7B**

| test set | SFT | E2 | E3b | E3b − E2 | p |
|---|---|---|---|---|---|
| v3 test | .651 | .698 ± .078 | **.777 ± .011** | +7.9 [+6.2, +9.5] | .016 |
| v3 out-of-domain | .583 | .600 ± .040 | .635 ± .037 | +3.5 [−0.3, +7.1] | .087 |
| v3 hard out-of-domain | .474 | .602 ± .104 | **.732 ± .051** | +13.0 [+10.0, +16.1] | .020 |
| v4 test | .667 | .678 ± .044 | **.732 ± .016** | +5.4 [+4.2, +6.7] | .008 |
| v4 out-of-domain | .469 | .468 ± .055 | .509 ± .012 | +4.2 [+2.1, +6.3] | .075 |

**4B**

| test set | SFT | E2 | E3b | E3b − E2 | p |
|---|---|---|---|---|---|
| v3 test | .748 | .833 ± .016 | .834 ± .030 | +0.1 [−1.1, +1.3] | .47 |
| v3 out-of-domain | .785 | .744 ± .009 | .730 ± .017 | −1.4 [−3.0, +0.4] | .91 |
| v3 hard out-of-domain | .711 | .873 ± .023 | .853 ± .049 | −1.9 [−3.5, −0.2] | .73 |
| v4 test | .763 | .841 ± .009 | .842 ± .019 | +0.1 [−0.8, +1.0] | .48 |
| v4 out-of-domain | .593 | .654 ± .032 | .671 ± .027 | +1.7 [+0.3, +3.1] | .17 |

**At 8B the regret reward wins clearly.** E3b beats E2 on all five test sets. Every E3b seed is above every E2 seed on all of them except v3 out-of-domain. E3b is also far more stable across seeds, as in v3: its seed sd is .003 to .011, against .030 to .120 for E2.

**At 1.7B it wins on three of five sets.** E3b beats E2 on v3 test, hard out-of-domain and v4 test. It is ahead on the other two, but not significantly across seeds.

**At 4B the two rewards are level.** Both are far above SFT on four of the five sets.

**Against SFT,** E3b beats SFT alone on every test set at 1.7B (by 4.0 to 25.8 points) and at 8B (by 6.4 to 25.0 points). At 4B both rewards beat SFT on four sets and fall 4-5 points below it on v3 out-of-domain. E2 is clearly above SFT only at 4B.

**Routing versus capability.** For SFT, forcing every answer to reason is the most accurate control at every size. Under automatic routing it loses accuracy by choosing fast modes too often. At 8B, E3b under automatic routing reaches the accuracy of SFT forced to reason:

| test set | 8B E3b, auto | 8B SFT, forced reasoning |
|---|---|---|
| v3 test | .889 | .891 |
| v3 hard out-of-domain | .945 | .937 |
| v4 test | .837 | .841 |
| v4 out-of-domain | .730 | .720 |

### 5.3 Token cost

The step-25 gains are not free. Under automatic routing, every arm at step 25 generates more tokens than its SFT start:

- **E3b:** starts 78-100% of answers in reasoning mode and uses 65-118 tokens per question, against SFT's 11-67.
- **E2:** uses fewer tokens than E3b and reasons less often.

At 1.7B and 8B, E3b's accuracy lead over E2 comes with these longer answers. The policy learned at the validated step is therefore closer to "reason on almost everything, briefly" than to a selective router. This matters for the framing of the result: in this setting the regret reward's main effect is to stop the policy from collapsing to short, wrong answers, rather than to save tokens. [TODO: decide whether to report a token-price sweep with λ varied, as in v3.]

### 5.4 Results at the planned 150 steps

At step 150, the end of the planned schedule, the picture is different:

- **4B:** SFT beats both rewards on every test set (v3 test .748 against .658 for E2 and .597 for E3b), and both rewards roughly halve the tokens.
- **1.7B:** both rewards stay within a few points of SFT.
- **8B:** E3b beats E2 on every test set (v3 test +10.3, p = .004), but beats SFT only on the two v4 sets.

E2 collapses towards very short answers (11-17 tokens at 8B). E3b keeps a larger token budget and loses less accuracy, which is consistent with the regret term resisting the collapse. We report these numbers because they were the planned endpoint, but they come from overtrained policies.

## 6. Ablations at 4B

### 6.1 Training length

Section 5.1 already shows the effect of training length. We also scored the 4B checkpoints at steps 25, 50 and 100 on test, before the validation protocol existed, so these numbers are exploratory:

- **v3 test:** E2 falls .833 → .827 → .682 → .658 over steps 25, 50, 100 and 150, and E3b falls .834 → .793 → .647 → .597.
- **Answer length:** the collapse happens between steps 50 and 100, as answers shorten to 13-41 tokens. E2 switches to the one-step decision mode; E3b keeps reasoning but writes much less.

### 6.2 Probe features

The main E3b runs use a probe on MiniLM sentence embeddings. In v3 the probe used Qwen3-4B's final hidden state at the last prompt token. We refit the cross-fitted probe on those hidden states (same items, folds and seed) and retrained 4B E3b with it for five seeds ("e3bh"). These runs were evaluated at step 150 only.

| probe features | router utility (oracle .884) | AUROC jev / direct / cot |
|---|---|---|
| MiniLM | .839 | .677 / .743 / .740 |
| Qwen3-4B hidden state | .840 | .759 / .805 / .867 |

The hidden-state probe predicts per-mode correctness much better and is better calibrated, but it picks modes no better.

At step 150, e3bh beats the MiniLM E3b on four of five test sets (v3 test +7.2 points, p = .040; v4 test +3.2, p = .036) and draws level with E2, but does not beat it. Probe features are therefore a minor factor next to training length.

## 7. Discussion

**Does the regret reward scale?** Under the validated protocol it helps at 1.7B and 8B, and at 8B the effect is large and consistent. It does not help at 4B. A difference between the 4B pool and the others may explain this, but it is untested. The 4B pool has the smallest share of items where a fast mode is clearly best (8%, against 20% at 1.7B and 12% at 8B). The reward has little room to teach fast routing there, and E2 already reasons on most items.

**Relation to the v3 result.** At the validated step, v4 4B reaches close to the published v3 accuracy (83.3% and 83.4% against 85.7% and 88.6% on the same sealed test). However, E3b's lead over E2 does not reproduce at 4B. The v3 runs used a different corpus, a hidden-state probe and a single schedule. [TODO: say whether v3 checkpoints at earlier steps exist, and whether v3 was evaluated at its final step only.]

**What the learned policy does.** At the validated step the best policies reason on most questions. The accuracy gains over SFT come mostly from fixing routing, because SFT under automatic control picks fast modes too often. They do not come from cheaper answers. A selective router that keeps most of this accuracy while answering many questions in a fast mode is the goal that remains open.

**Overtraining.** Both rewards degrade with more GRPO steps, together with shorter answers. The regret term is annealed to zero by step 90, and E3b's decline continues past it. [TODO: decide whether to test a non-annealed regret weight or a token-length floor.]

## 8. Limitations

- **Seeds.** Five seeds per arm puts the smallest possible permutation p at .004. For E3b at 8B, two differences (hard out-of-domain at step 150; v3 out-of-domain at step 25) rest on few seeds with large spread.
- **Stopping step.** The step is chosen from six saved checkpoints, and the earliest one won everywhere, so an earlier step might do better; that was not tested. For two of six choices val_v4 could not separate the top steps.
- **Ablation coverage.** The probe ablation was run at step 150 only, and at 4B only.
- **Evaluation sample.** v4 out-of-domain is scored on a fixed 1,200-item sample of its 3,804 items.
- **v3 equivalence.** The planned check that v4 profiling reproduces the stored v3 profiles could not be run, because those files were not available to this project.
- **One preempted run.** One 8B E3b seed was preempted six times and resumed from its step-50 checkpoint.
- **SFT baseline.** The SFT model is a single run per size.

## 9. Reproducibility and cost

Code, queues, per-run logs and every number in this paper are in this repository:
- the results in `docs/v4-results.md` and `docs/data/v4_results.json`;
- the per-item completions in a private bucket. [TODO: decide what to release.]

All compute was on spot instances that deleted themselves:

| item | cost (USD) |
|---|---|
| Profiling, four sizes × 40,504 items (L4 GPUs) | about 6 |
| SFT and GRPO, 1.7B and 4B (TPU v5e) | 21.4 |
| SFT and GRPO, 8B, seeds 0-2 (TPU v6e) | about 22 |
| Evaluation of the main runs | about 5 |
| Follow-up studies (training length, 8B seeds 3-4, hidden-state probe) | about 19 |
| Stopping-step validation and test | about 16.5 |
| Orchestrator machines, and about $4 lost to a startup-check bug | about 7 |
| **Total** | **about 98** |

Line items are rounded from `docs/v4-compute.md`. The answer-key audit used the Gemini API and is not included.

## Related work

[TODO: add and check references. Areas to cover:
- adaptive computation and early exit;
- deciding when to reason or how long to reason in language models;
- GRPO and RL from verifiable rewards;
- reward shaping with learned value estimates;
- probing hidden states for answer correctness.]

## Appendix A: Validation curves

Full curves for all six steps are in `docs/v4-results.md`, section "Stopping step chosen on validation".

## Appendix B: Step-150 tables

Full step-150 tables per size are in `docs/v4-results.md`.
