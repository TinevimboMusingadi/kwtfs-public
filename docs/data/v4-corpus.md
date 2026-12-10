# The v4 candidate pool: stages B1-B6

Written 2026-12-03. The governing spec is `docs/v4-data-plan.md` (knowing-when-to-think-fast-slow, branch `kwt-text-modes-xzhdk6`, commit 304498d). This note covers its stages B1-B6, which build the candidate pool. Stages B7 onward (answer-key audit, profiling, labels, selection) are later phases; what they need from this one is listed at the end.

Every number is in the generated [v4_build_report.md](v4_build_report.md) (from `v4_build_report.json`); none is typed here. Sources, licences and hashes are in the v4 register in [SOURCES.md](SOURCES.md).

No model was run, and no item carries a mode label.

## Rebuild with one command

```
pip install -e ".[data]"
export HF_HUB_DISABLE_XET=1          # the Xet transfer hosts are not on the allowlist
python -m kwtfs.data.register --fetch # B1-B2: downloads, file hashes, REGISTER.json
python -m kwtfs.data.build_v4         # B3-B6 and split planning
```

Mirror (2026-12-04): every file in `data/kwtfs/v4/` plus `REGISTER.json` is in `gs://tpu-builder1-kwtfs/v4/corpus/`. That is a private bucket in tpu-builder1 (us-central1, uniform access, public access prevention enforced). After upload, the split files were downloaded again and checked against `MANIFEST.sha256`; all match.

The build is deterministic (seed 0). On 4 CPU cores it takes about 25 minutes the first time, most of it the embeddings, and a few minutes after that, because embeddings are cached by text hash.

## Stages

| stage | code | output (in `data/kwtfs/v4/`) |
|---|---|---|
| B1 register | `kwtfs/data/register.py` | `sources_v4.json`, and the register table in SOURCES.md |
| B2 download | `register.fetch` | `data/kwtfs/raw/`, `REGISTER.json` (sha256 per file) |
| B3 normalise | `kwtfs/data/loaders_v4.py`, `kwtfs/data/generators.py`, `schema.problems_v4` | `pool_raw.jsonl` |
| B4 length | `build_v4.prompt_tokens` | drops in the report |
| B5 MinHash | `dedup.contaminated_mixed`, `dedup.dedup` | `pool_dedup.jsonl` |
| B6 semantic | `kwtfs/data/semantic.py` | `semantic_pairs.jsonl`; `docs/data/semantic_handcheck.json`; `docs/data/semantic_calibration.json` |
| splits | `build_v4.assign_splits` | `pool.jsonl`, `test_v4.jsonl`, `val_v4.jsonl`, `ood_v4.jsonl`, `v3_{test,val,ood,ood_hard}.jsonl`, `MANIFEST.sha256` |

### v3, unchanged

`build_v4.v3_items` rebuilds v3 with the v3 code (`kwtfs.data.build.build`, seed 0). It applies the v3 512-token drop (cot and think prompts, Qwen3-1.7B tokenizer) and `docs/data/audit_decisions.json`. The rebuild gives the same total as v3 (`matches_v3_count` in the report).

- The v3 test, val, OOD and hard-OOD rows are written in the v3 row format (the v3 fields in v3 order, plus the provenance hash) to `v3_<split>.jsonl`. They never enter the pool, and they sit on the evaluation side of B5 and B6.
- The v3 sft and rl rows enter the v4 pool with their v3 ids (`meta.v3_split`).

### B1-B2 register and download

The register records, for every source: the Hub id, config, the splits used, the licence tag, the card terms, the redistribution decision, the mode it should stress and why, the download date, and a content hash.

Train sources:
- kept from v3: bev-decision, GSM8K (plus a top-up of train rows v3 did not sample), AQuA-RAT, ARC, OpenBookQA, CommonsenseQA, and the v3 procedural genres;
- new: SVAMP, MAWPS, MATH (numeric answers, levels 1-3), StrategyQA, BoolQ, PIQA, Social IQa, WinoGrande, HellaSwag, QuaRTz, LogiQA, ProofWriter, FOLIO, SciQ and NumGLUE (types 1, 3 and 4).

Evaluation only: MMLU-Pro, BBH, and the test or validation split of every train source. GPQA is gated for the read token, so it is not yet in the dedup.

### B3 normalise

Each loader maps rows to `Item` and sets `skill`, `lang`, `answer_type` and `source_split`. Options are shuffled with a fixed per-item seed. `schema.problems_v4` adds three rules to the v3 check:
- the skill must be one of `schema.SKILLS`;
- `source_split` must be `train` or `generated`;
- an option list needs at least two options.

The new generators ([generators.py](../../kwtfs/data/generators.py)) all have exact gold and knobs:

| family | knobs |
|---|---|
| dates | span (7, 60 or 1000 days), 1-3 chained shifts (month ends, leap days); weekday, date-after, days-between, yes/no |
| counting | letters in 1, 4 or 8 words; objects over 3, 6 or 10 mentions |
| sort and rank | list length 3, 5 or 8, close values, rank asked; alphabetical; ranking chains of 3-5 people |
| units | 1-3 unit hops, decimals; compare with a tiny or large gap |
| multi-step comparison | 1-3 operations per side; gap 1-3 or large |
| compare, extended from v3 | digits 2-9; gap tiny, small or large; framings "more than", "at least", "not more than", "less than" |
| arith, extended from v3 | digits 1-5; steps 1-5 (receive, send out, double, split); options shown for half |
| logic grid | 3-5 people, houses and pets; direct or relational clues; exactly one solution, checked by brute force |
| object tracking | 1, 2, 3, 5 or 7 swaps among 3-5 people |

Balance is built in and tested ([test_generators.py](../../tests/test_generators.py)):
- yes/no gold alternates;
- the yes/no option order comes from a hash, so it never gives the answer away;
- the gold position cycles through every slot;
- numeric items show options for exactly half of them.

Every gold answer is re-derived from `meta` in the tests.

### B4 length

The cot profiling prompt is rendered and counted with the Qwen3-1.7B tokenizer. Items over 448 tokens, the RL budget, are dropped, so nothing is profiled that RL cannot train on. This applies to the v3 sft and rl rows as well. The frozen v3 evaluation sets are not touched. `meta.prompt_tokens` stores the count.

### B5 MinHash

- **Train/eval line.** A pool item is dropped when its word-5-gram Jaccard with any evaluation item is 0.8 or more. The gold is not compared. This is stricter than the plan's same-gold rule, because a copied evaluation question with a different key is still a leak.
- **Inside the pool**, the v3 rule applies: Jaccard 0.8 or more and the same gold.

Every comparison uses the question plus its sorted options (`loaders_v4.dedup_text`). When one side has no options, a second, stem-only pass runs. That pass is what catches MATH problems copied into MMLU-Pro.

### B6 semantic

`all-MiniLM-L6-v2` runs with onnxruntime on CPU. A pair at or above a cosine of 0.85 is dropped as a duplicate when the review rule agrees (`semantic.duplicate_rule`):
- the gold is the same;
- the numbers are the same;
- for passage items (BoolQ, QuaRTz, LogiQA), the numbers and wording are compared on the question line, which must share at least 30% of its words.

Templated sources are exempt: the generators, the v3 procedural genres, bev states and ProofWriter theories. FOLIO is exempt inside the pool only, because one premise set carries several conclusions by design and FOLIO is held out whole; it still goes through the evaluation check.

**How the threshold and the rule were set** ([semantic_handcheck.json](semantic_handcheck.json)):
- I read 200 nearest-neighbour pairs, 40 in each cosine band from 0.85 to 1.00, and judged each one by hand.
- The first rule ("same gold, same numbers, same option set") had precision 0.857 and recall 0.783 on those pairs. It flagged one passage with two different questions, and two FOLIO stories with different conclusions. It missed the same science question with other distractors, and BoolQ questions reworded over a slightly different passage version.
- The revised rule above reaches precision 0.957 and recall 0.957 at 0.85.
- Real duplicates occur in every band down to 0.85, so the lowest band gives the best recall at no cost in precision. Recall below 0.85 was not measured.
- Each build also writes a fresh 200-pair band sample with the rule's verdicts (`semantic_calibration.json`).

The hand-check also found a QuaRTz pair with identical text and options but opposite gold. That is a key error for the B7 audit.

### Splits

The held-out sets were chosen before any profiling.

- **ood_v4**:
  - whole held-out sources: StrategyQA and FOLIO;
  - whole held-out generators: logic grids (constraint solving) and object tracking. No other source or generator trains these skills.
- **test_v4** (about 1,500): a slice of every other new source (80 items) and generator (60), stratified by domain, skill and knob.
- **val_v4** (about 600): 30 per source and 25 per generator, drawn the same way.
- **pool**: the rest, including the v3 sft and rl rows. Phase 3 labels it and selects the sft and rl sets.
- **v3 test, val, OOD and hard OOD**: unchanged (`v3_*.jsonl`).

`MANIFEST.sha256` holds the sha256 of every split file.

## What changed after the data plan arrived, and why

The first version of this branch was built from the general v4 plan. Aligning with the data plan:

1. **Length filter.** It was 512 tokens on the longest of cot and think, as in v3. It is now 448 tokens on the cot prompt, applied to the v3 sft and rl rows too (B4).
2. **Semantic dedup.** It used fixed thresholds (0.93 or 0.95 with the same gold, 0.97 with any gold). It now uses the plan's design, a threshold plus a review rule, with both set on 200 hand-checked pairs (B6). The any-gold 0.97 shortcut is gone; B5 still drops near-copies of evaluation items whatever their gold.
3. **Generators.** Added object tracking, compare extended (digits 2-9, gaps from 1, negated framings) and arith extended (1-5 steps). Logic grids use 3-5 people with two attributes (house and pet) rather than three. A third attribute multiplies the brute-force uniqueness check, and two already give relational chains that need several steps.
4. **Sources.**
   - Added SciQ, which I had first rejected as non-commercial (CC-BY-NC-3.0). The plan lists it, and research use is allowed, so it ships ids only.
   - Added NumGLUE types 1, 3 and 4 from `tasksource/num-glue` (Apache-2.0 tag). Type 2 and types 5-8 are left out: 5-6 are long passages, 7 is NLI, and 8 repeats MAWPS and ASDiv.
   - ASDiv stays rejected: it has no train split.
5. **MATH** is limited to levels 1-3, as the plan says. Answers stay integer or decimal only: `profile.grade` compares the last number in a completion, so a fraction gold such as 3/4 could not be graded exactly.
6. **Splits.**
   - Added `val_v4`, and sized `test_v4` to about 1,500.
   - Held out object tracking as a second whole generator.
   - The frozen v3 sets are now written in the v3 row format, so their hashes can be compared with the GCS copies.
7. **Stage files.** Added `sources_v4.json`, `pool_raw.jsonl` and `pool_dedup.jsonl`.
8. **Quotas.** Trimmed so the candidate pool lands inside the plan's 30-40k.

What I kept, on purpose:
- the stricter any-gold rule on the train/eval line in B5;
- question plus options as the dedup key, because comparing the question alone wrongly matched PIQA goals and bev headline tests that differ only in their options;
- all BBH tasks on the evaluation side, not only the multiple-choice ones: more coverage only makes the check stricter;
- `meta.expected_mode`, a planning prior from the register and the knobs, never a label.

## Acceptance against section 13 (the items that touch B1-B6)

| item | status |
|---|---|
| 1. every split file hashed in `MANIFEST.sha256` | done for the candidate splits and the v3 sets (`items_v4.jsonl` itself is B10) |
| 4. SOURCES.md has a decision with numbers for every source | done: role, licence, card terms, redistribution, date and content hash per source; row counts in `sources_v4.json` and the build report |
| 8. the pipeline rebuilds from raw downloads with one command, and its tests pass | done: two commands (fetch, then build); `pytest` passes |
| section 3, candidate pool 30-40k | see `by_split` and `total` in the build report |
| section 3, open-answer share 20-30% | see `open_answer_share` in the build report |
| section 3, no near-duplicates across splits | B5 and B6 run before any split; no near-duplicates remain at the B5 and B6 thresholds |
| section 10, v3 sets byte-identical | rebuilt and hashed here; **not yet compared with the v3 originals**: no bucket visible to the tpu-builder1 service account holds the v3 kwtfs files, so they must live elsewhere |

| 5. `audit_decisions_v4.json` exists, with the human spot-check result | the audit is done ([audit_v4.md](audit_v4.md)); the human spot-check of 100 decisions is pending |

Items 2, 3, 6, 7 and 9 belong to B8-B11.

**After B7** the candidate set is 38,596 items (pool 32,837, test_v4 1,412, val_v4 543, ood_v4 3,804). The split files in `data/kwtfs/v4/` and on GCS have the audit applied. The pre-audit files are kept under `v4/corpus/pre_audit/`.

## What later stages need from this one

- **B7 audit.**
  - Audit every non-procedural item in `pool.jsonl`, `test_v4.jsonl`, `val_v4.jsonl` and `ood_v4.jsonl`.
  - Start with the QuaRTz pair the hand-check found with opposite golds. A quick pass for identical text with different gold across the pool would find others like it.
  - BoolQ and StrategyQA lean towards "yes" upstream (see `yes_no_gold`); the generators are exactly balanced.
- **B8 profiling.**
  - Profile `pool.jsonl`, `test_v4.jsonl`, `val_v4.jsonl`, `ood_v4.jsonl` and the four `v3_*.jsonl` files on all four sizes.
  - Every prompt is within 448 tokens (see `max_prompt_tokens`).
  - Items with options need three modes; open-answer items need two.
- **Before B8**, compare the four `v3_*.jsonl` hashes with the frozen v3 files, wherever they are stored. None of the buckets the tpu-builder1 service account can see holds them. If they differ, use the originals and record why.
- **Plan 11, contamination.** The original-against-perturbed probe needs a model, so it belongs in the P1 pilot.
- **B9-B10 selection.** Use `meta.expected_mode` only to check the label mix you get against the plan. Report how often the prior matched the measured label, per source and size.
- **Licences.** PIQA, Social IQa, WinoGrande, LogiQA, ProofWriter, FOLIO and NumGLUE ship ids only. SciQ is non-commercial.
