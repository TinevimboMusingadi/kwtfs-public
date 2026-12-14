# R4 stage 1: do thinking budgets carry signal?

Written 2026-12-14. This is a feasibility measurement only. Stage 2 (budget modes in the format, SFT and GRPO) has not been started and needs the author's go.

The numbers are in [data/r4_budget.json](data/r4_budget.json). The code is `kwtfs/data/budget_r4.py`, the VM script is `scripts/gpu_r4_vm.sh`, and the raw outputs are in `gs://tpu-builder1-kwtfs/v4/r4/<size>/` (`budget.jsonl` and `hidden.npz`).

## Question

Today the model picks one of three modes:
- **jev:** a one-step decision from the option-letter logits;
- **direct:** a short answer, at most 48 tokens;
- **cot:** reasoning, at most 256 tokens.

The idea is to let it also pick how much to think, and in which style, with a probe-based regret reward as in E3b. Before building that, stage 1 asks three questions:
1. Does the best budget vary from question to question, and how much would an oracle budget router gain?
2. Can a probe on the model's hidden state predict the best budget better than a MiniLM probe?
3. Does Qwen3's native thinking mode do better than today's cot prompt at a matched budget?

## Design

**Models and items.**
- Qwen3-1.7B, 4B and 8B.
- 1,500 items from the v4 training pool (`train_pool.jsonl`), stratified by source. Each source gets its pool share, and the items are chosen by a fixed hash of the id.
- All 543 val_v4 items, as the held-out set for the probe.
- Nothing from any test split.

**Budgets.**
- **cot:** today's profiling prompt (no-think chat template, reasoning in the answer) at 32, 64, 128 and 256 tokens.
- **think:** Qwen3's native thinking (the template without the empty think block) at 128, 256 and 512 thinking tokens.
- **Sampling:** K = 4 samples per item and style at temperature 0.7, top_k 50, as in the v4 profiling.
- **One draw per budget ladder.** Each sample is drawn once at the largest budget, and a smaller budget b is that same sample cut at b tokens. This is exact, because sampling is autoregressive: the first b tokens of a 256-token draw are a draw from a b-token cap. It also makes the budgets paired, which lowers the noise in comparisons between them.

**Cut and force.** The rule is the same at every budget.
- **Ended within b:** a sample that ended on its own within b keeps its own answer and its own length.
- **Cut:** otherwise the token ids up to b are kept and a fixed suffix is appended. For cot the suffix is "\n<answer>". For think it is a closing line, then "</think>", then "<answer>". A short answer (at most 12 tokens) is then generated greedily.
- **Thinking that closed early:** a think sample whose thinking closed before b is forced to answer in the same way, right after its own "</think>".
- **Token count:** the reasoning tokens plus the forced answer tokens.

**jev and direct** are not recomputed. They are read from the full-v4 profiles, as is today's cot label: unforced, cut at 256, with top-up samples. That cot label is reported as "cot (today)".

**Utility.** U = p − λt with λ = 0.0005. jev uses its soft p_gold and costs 1 token. Exact ties go to the cheaper arm.

**Split-half oracle.** An oracle that picks the best of many noisy arms per item is biased upward: with K = 4, the maximum of several noisy estimates is high by chance. So I also report a split-half oracle. It picks the arm on samples 1 and 3 and scores it on samples 2 and 4, then the other way round, and averages the two. This removes most of the bias. It is a conservative estimate, because it selects on only two samples.

**Probes.**
- One linear probe per arm, following `kwtfs.mode_value.fit`: a logistic probe on the K outcomes, with L2 strength chosen by 3-fold CV on log-loss, plus a ridge regression on log tokens.
- Each probe is fitted on the 1,500 train items and scored on val_v4.
- **Hidden features:** the final normed hidden state at the last token of the auto prompt (`fmt.chat_prompt`), as in follow-up C. The dimensions are 2,048 for 1.7B, 2,560 for 4B and 4,096 for 8B.
- **MiniLM features:** the cached embeddings that `select_v4` used.
- **Router:** for each item it picks the arm with the highest predicted utility, and is scored on the measured utility.

**Deviation: hidden states.**
- vLLM 0.23.0 could not supply hidden states: its `PoolerConfig` rejected the `normalize` argument that the last-token pooling setup needs.
- The hidden states were taken with transformers on the same L4 instead, in about 80 seconds per size, so the TPU job was not needed.
- With left padding the position ids are rebuilt from the attention mask, so every prompt sees the same positions as when run alone.

**Compute.**
- Three spot L4 VMs (g2-standard-8, us-east1-c), one per size, each deleting itself when done.
- Run times were 0.52 h for 1.7B, 1.02 h for 4B and 2.92 h for 8B, with no preemptions.
- That is 4.46 L4-hours, about $1.3 at the assumed $0.30/h.

## Results

### Accuracy and tokens per budget

Train sample (n = 1,500), accuracy / mean tokens. "cot (today)" is the existing profile label: unforced, so a sample cut at 256 scores as wrong.

| arm | 1.7B | 4B | 8B |
|---|---|---|---|
| jev | .401 / 1 | .451 / 1 | .512 / 1 |
| direct | .312 / 10 | .355 / 12 | .454 / 6 |
| cot (today) | .611 / 125 | .770 / 103 | .754 / 109 |
| cot 32 | .359 / 37 | .485 / 37 | .497 / 37 |
| cot 64 | .468 / 64 | .603 / 63 | .614 / 63 |
| cot 128 | .596 / 97 | .734 / 87 | .742 / 88 |
| cot 256 (forced) | .654 / 126 | .797 / 103 | .798 / 109 |
| think 128 | .450 / 133 | .514 / 133 | .563 / 133 |
| think 256 | .583 / 253 | .619 / 255 | .660 / 258 |
| think 512 | .722 / 433 | .751 / 445 | .774 / 462 |

On val_v4 the pattern is the same at higher levels. For example, at 8B: cot 32 .666, cot 128 .841, cot 256 .869, think 512 .868 at 421 tokens.

What the table shows:
- **Accuracy rises steadily with the cot budget**, and most of the gain comes by 128 tokens. The median natural cot length is 72-83 tokens, so 256 is rarely binding.
- **Forcing an answer at the cap is a free gain.**
  - 6-13% of cot samples hit 256 tokens. Today those score as wrong.
  - Forcing an answer gets 32-45% of them right.
  - That lifts the accuracy of the forced-cot control by 2.7-4.4 points (cot (today) against cot 256 forced) at the same token cost.
  - It needs no training: an evaluation and runtime change.
- **Native thinking is much less token-efficient** than the cot prompt at this scale of budget.
  - Within 512 tokens, the thinking closes on its own in only 39-47% of samples. The median closing length is 300-345 tokens.
  - At about 130 tokens, think is 15-22 points below cot 128.
  - Only at 512 tokens does it reach cot 256's accuracy, and it passes it only at 1.7B (+6.8 points), at 3.4 times the tokens.

### Does the best budget vary?

**Among the cot budgets alone,** the share of train items whose U-optimal budget is each one:

| size | cot 32 | cot 64 | cot 128 | cot 256 |
|---|---|---|---|---|
| 1.7B | .46 | .19 | .21 | .14 |
| 4B | .54 | .18 | .16 | .11 |
| 8B | .53 | .19 | .17 | .10 |

Taken at face value, the best budget varies a lot. But much of the cot 32 share consists of items that every budget gets right or every budget gets wrong; for those, the cheapest budget wins on tokens alone.

**By genre,** cot 32 is the U-optimal budget for 67-83% of reading, commonsense and knowledge items at every size. For arithmetic and sorting it is the U-optimal budget for only 18-26%. Most of the between-question variation is therefore already explained by the item's genre. Today's three modes partly capture that: jev and direct cover the commonsense and knowledge items.

**Items where reasoning helps.** These are items where cot 256 beats both fast modes by at least 0.25 in accuracy: 42% of the train sample at 1.7B, 51% at 4B and 42% at 8B. On them, a shorter budget is as accurate as cot 256 this often:

| size | cot 32 | cot 64 | cot 128 |
|---|---|---|---|
| 1.7B | .25 | .47 | .77 |
| 4B | .36 | .56 | .81 |
| 8B | .33 | .51 | .81 |

So 128 tokens is enough for about four in five of these items, and 32 tokens for about one in three.

**Oracle utility on the train sample.** Each cell is best fixed arm / in-sample oracle / split-half oracle.

| arm set | 1.7B | 4B | 8B |
|---|---|---|---|
| cot budgets only | .591 / .685 / .606 | .745 / .802 / .752 | .743 / .793 / .730 |
| three modes, today (jev, direct, cot today) | .549 / .747 / .736 | .718 / .808 / .796 | .700 / .821 / .810 |
| three modes, cot 256 forced | .591 / .756 / .735 | .745 / .822 / .802 | .743 / .832 / .815 |
| jev + direct + four cot budgets | .591 / .785 / .732 | .745 / .842 / .797 | .743 / .846 / .802 |
| jev + direct + cot and think budgets | .591 / .827 / .762 | .745 / .864 / .811 | .743 / .869 / .820 |

What the oracles show:
- **In-sample:** adding the cot budgets to the three-mode oracle gains 2-3 points of utility.
- **Split-half:** that gain disappears. The split-half oracle with budgets is 0.3, 0.5 and 1.3 points *below* the three-mode oracle with cot forced at 256.
- **So the per-item best budget is mostly sampling noise at K = 4.** The question-level signal that a router could learn is small.
- **Native thinking:** adding the think budgets gains 0.4 to 2.7 split-half points. Almost all of it is think 512 on hard items at 1.7B, which is the most expensive arm.
- **val_v4 gives the same picture.** With cot 256 forced, the split-half oracles are three modes .801 / .884 / .889 against three modes plus cot budgets .802 / .873 / .881.

### Can a probe predict the best budget?

Probes are fitted on the 1,500 train items and scored on val_v4 (n = 543).

**AUROC per arm.** The label is that the arm is right on at least half its samples.

| size | features | jev | direct | cot 32 | cot 64 | cot 128 | cot 256 | think 128 | think 256 | think 512 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.7B | MiniLM | .59 | .67 | .69 | .65 | .65 | .63 | .65 | .69 | .69 |
| 1.7B | hidden | .58 | .66 | .75 | .78 | .78 | .72 | .72 | .78 | .79 |
| 4B | MiniLM | .67 | .71 | .64 | .65 | .65 | .64 | .64 | .69 | .69 |
| 4B | hidden | .73 | .77 | .74 | .82 | .82 | .76 | .76 | .80 | .78 |
| 8B | MiniLM | .72 | .71 | .67 | .68 | .65 | .61 | .69 | .70 | .69 |
| 8B | hidden | .74 | .75 | .78 | .79 | .79 | .75 | .76 | .77 | .78 |

**Router utility on val_v4.** Best fixed arm (cot 256 forced): .691 / .841 / .826.

| router arm set | 1.7B MiniLM | 1.7B hidden | 4B MiniLM | 4B hidden | 8B MiniLM | 8B hidden |
|---|---|---|---|---|---|---|
| three modes (cot 256 forced) | .698 | .700 | .844 | .841 | .826 | .840 |
| jev + direct + four cot budgets | .693 | .703 | .840 | .829 | .825 | .834 |
| jev + direct + cot and think budgets | .693 | .710 | .840 | .824 | .825 | .835 |

What the probes show:
- **AUROC:** the hidden-state probe predicts per-budget correctness clearly better than MiniLM, by 0.06 to 0.17 AUROC on the cot budgets, as follow-up C found for the modes.
- **Routing:** that does not turn into better routing.
  - Adding budgets to the router's choices changes its utility by +0.3 points at 1.7B, −1.2 at 4B and −0.6 at 8B, all with the hidden probe.
  - With MiniLM, the change is −0.1 to −0.5 points.
  - All of these are within the noise of a 543-item set. The standard error of a paired difference is about one point.
- **Hidden-state router choices:** it spreads its choices over the budgets (cot 256 about half the time, cot 128 about a fifth). It does not gain over always using cot 256 forced, except at 1.7B, by about a point.
- **Small training set:** the probe was fitted on 1,500 items rather than the 15,000 the E3b probe used. A larger fit would help somewhat, but the split-half oracle above puts a low ceiling on what any router can gain.

### Does a reasoning style help?

Not at these budgets and this token price.
- **At matched budgets,** native thinking is less accurate than the cot prompt: think 128 against cot 128 is .45 vs .60 at 1.7B, .51 vs .73 at 4B and .56 vs .74 at 8B.
- **Under U,** its best fixed budget is 9 to 22 points below cot 256 forced, on both item sets.
- **It costs more because the thinking is longer.** Qwen3 often thinks past 512 tokens even on short items.
- **Where it helps:** at 1.7B, think 512 is the most accurate arm. It is the U-optimal arm for 7.7% of train items, and it accounts for the 1.7B gain in the "everything" oracle.
- **Price sensitivity:** at a lower token price (λ well below 0.0005), a long-thinking arm for the hardest items could pay off. At the project's λ it does not.

## Recommendation

**Do not build stage 2 as specified.** The three questions have clear answers at K = 4 on 2,043 items and three sizes.
1. **Budgets look varied only in-sample.** The best budget seems to vary from question to question, but once sampling noise is removed (the split-half oracle), a per-question budget gains nothing over the three-mode oracle with a 256-token cot.
2. **A probe cannot exploit budgets.** The hidden-state probe predicts per-budget correctness well (AUROC .72-.82), but a probe router with budgets is no better than one without them on val_v4, at any size.
3. **Native thinking does not pay** at λ = 0.0005. It needs about 300+ tokens to close and is less accurate than the cot prompt at matched budgets.

**What is worth doing instead.**
- **Force an answer at the cot cap**, in evaluation and in the runtime. This is a training-free change.
  - Today a cot that reaches 256 tokens gets no answer. Forcing "<answer>" there lifts the accuracy of the forced-cot control by 2.7-4.4 points at the same token cost.
  - It should also help the trained routers, which start most answers in cot.
  - It changes the evaluation protocol, so earlier results would need to be rescored. That is why it needs the author's decision.
- **If budgets are still wanted, measure more before building.** Re-measure with K = 8 (or 16) on a few thousand items, using cot 64 and cot 256 only, to see whether a two-level budget survives the split-half test. That costs about 2-3 L4-hours for 1.7B and 8B together, under $1.

**Stage 2 design, if the author wants it anyway.** This is the minimal version that the data could support.
- **Format:** one extra mode tag, `<mode:cot-short>`, for reasoning capped at 64 tokens, alongside `<mode:cot>` at 256. A cut cot is forced to `<answer>` in both. No native-thinking mode.
- **Labels:** profile the 15,000 v4 training items at cot 64 and cot 256 with K = 8, as cut prefixes of one 256-token draw with forced answers (this code, without the think style). jev and direct come from the existing profiles.
- **Probe:** a hidden-state probe (`budget_r4.probe_study` on all 15,000 items), cross-fitted with 5 folds as in `mode_value.annotate`, giving utilities for jev, direct, cot-short and cot.
- **SFT:** as in v4, with cot-short targets taken from self-distilled traces that finish within 64 tokens.
- **GRPO:** E3b with the regret term over the four arms, against a control arm that is E3b with the three modes. Five seeds each, stopping step chosen on val_v4 as in R1.
- **Success criterion, fixed before test:** budget-regret E3b uses at least 15% fewer tokens than three-mode E3b at the R1-validated step, with accuracy within 1 point on val_v4.

**Stage 2 cost estimate.** Spot prices are as in `docs/v4-compute.md`.

| item | 1.7B | 8B |
|---|---|---|
| cot 64/256 profiling, 15,000 items, K = 8 (L4) | about 2.5 L4-h, under $1 | about 13 L4-h, about $4 |
| hidden states for the probe (L4, transformers) | under $0.1 | about $0.2 |
| SFT (v5litepod-1 / v6e-4) | about $1 | about $3 |
| GRPO: 2 arms x 5 seeds, 150 steps (v5litepod-4 / v6e-4) | about $8-10 | about $16-37 (follow-up B measured $1.64 per run without preemptions; the main 8B runs cost more because of preemptions) |
| validation (R1 protocol) and test | about $4 | about $12 |
| **total** | **about $15** | **about $35-55** |

## Caveats

- **Sampling noise.** K = 4 per budget makes per-item labels noisy. The split-half oracle treats that noise conservatively, because it selects on two samples. A router that pools across items can in principle do better than it. The probe routers are that test, and they did not do better.
- **Probe training size.** The probes were fitted on 1,500 items, not 15,000.
- **Forced-answer suffixes.** These are one fixed choice. A different closing phrase for native thinking could change think 128 and think 256 somewhat.
- **Sampling settings for thinking.** Native thinking was run at temperature 0.7 and top_k 50, the v4 settings, not Qwen's recommended thinking settings (0.6, top_k 20, top_p 0.95).
- **Only one token price.** Everything is at λ = 0.0005. A lower price favours longer budgets and native thinking.
