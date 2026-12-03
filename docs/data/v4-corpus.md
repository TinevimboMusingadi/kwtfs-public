# The v4 candidate pool (Phase 1)

Written 2026-12-03. This note explains how the v4 candidate pool is built and what Phase 3 needs to do with it. Every number is in the generated [v4_build_report.md](v4_build_report.md) (from `v4_build_report.json`); none is typed here. Sources, licences and hashes are in the v4 register in [SOURCES.md](SOURCES.md).

No model was run in this phase, and no item carries a mode label. The best mode for an item is measured on each model size in Phase 3.

## Rebuild

```
pip install -e ".[data]" onnxruntime tokenizers
export HF_HUB_DISABLE_XET=1          # the Xet transfer hosts are not on the allowlist
python -m kwtfs.data.register --fetch # pinned downloads, file hashes, REGISTER.json
python -m kwtfs.data.build_v4         # data/kwtfs/v4/* and docs/data/v4_build_report.*
```

The build is deterministic (seed 0). It takes about 20 minutes on 4 CPU cores, most of it the embedding pass.

## What goes in

1. **v3, unchanged.** `build_v4.v3_items` rebuilds the v3 items with the v3 code (`kwtfs.data.build.build`, seed 0), applies the v3 512-token prompt drop with the Qwen3-1.7B tokenizer, and applies `docs/data/audit_decisions.json`. The rebuild gives the same total as v3 (`matches_v3_count` in the report). The v3 sft and rl rows enter the v4 pool with their v3 ids, and `meta.v3_split` records where they were. The v3 test, val, OOD and hard-OOD rows stay frozen: they are written to `v3_frozen_rebuilt.jsonl`, never enter the pool, and are part of the evaluation side of the contamination check.
2. **New public sources** (train splits only), loaded by [loaders_v4.py](../../kwtfs/data/loaders_v4.py): SVAMP, MAWPS, MATH (numeric answers only), StrategyQA, BoolQ, PIQA, Social IQa, WinoGrande, HellaSwag, QuaRTz, LogiQA, ProofWriter and FOLIO. Also a GSM8K top-up of train rows v3 did not sample.
3. **New generators** ([generators.py](../../kwtfs/data/generators.py)), each with exact gold and difficulty knobs:

   | family | knobs | easy end | hard end |
   |---|---|---|---|
   | date arithmetic | span (up to 7, 60 or 1000 days), 1-3 chained shifts; weekday, date-after, days-between, yes/no | "Today is Friday. If you go forward 1 day..." | three shifts across month ends and leap days |
   | counting | letters in 1, 4 or 8 words; objects over 3, 6 or 10 mentions with multipliers and distractor categories | letters in one word | ten mixed mentions |
   | sorting and ranking | list length 3, 5 or 8; close values; alphabetical order; rankings from 2-4 pairwise clues | 3 numbers far apart | 8 numbers sharing leading digits |
   | unit conversion | 1-3 unit hops, decimals; compare two quantities with a tiny or large gap | minutes in 3 hours | millimetres in 2.75 kilometres |
   | multi-step comparison | 1-3 operations per side, gap tiny (1-3) or large | a product against a number, far apart | product plus remainder on both sides, 1 apart |
   | logic grids | 3-5 people, houses and pets; direct or relational clues | 3 people, direct clues | 5 people, only relational and negative clues |

   Balance is built in and tested ([test_generators.py](../../tests/test_generators.py)): yes/no gold alternates by index; option order for yes/no comes from a hash, so the order never gives the answer away; for other option sets the gold position cycles through every slot; numeric items show options for exactly half of them, so jev is possible on half and direct or cot only on the other half. Every gold answer is re-derived from the stored `meta` in the tests, and every logic grid is checked by brute force to have exactly one solution.

## Schema additions

`Item` gains `skill`, `lang` and `source_split`, with defaults, so v3 files still load. `answer_type` already existed and is now set for every new row. `schema.problems_v4` adds three rules on top of the v3 check: the skill must be one of `schema.SKILLS`, `source_split` must be `train` or `generated` (no upstream test row may enter the pool), and an option list needs at least two options. New genres (`commonsense`, `reading`, `logic`, `multihop`, `math`, `date`, `count`, `sort`, `units`) are accepted by the schema. The mode-tag vocabulary of the v3 models (`kwtfs.format.GENRES`) is left unchanged; Phase 5 decides the v4 tag set.

## Cleaning, in order

Each step's drops are counted per source in the report.

1. **Schema check** (`problems_v4`). Drops are mostly duplicate options in Social IQa and LogiQA.
2. **Long prompts.** As in v3, an item is dropped when its longest profiling prompt (cot or think) is over 512 Qwen3 tokens. The count is kept in `meta.prompt_tokens`, so the RL 448-token cut can be applied later without tokenising again.
3. **Sampling to quotas**, stratified by domain and difficulty knob, with 10% headroom for the later drops.
4. **Evaluation contamination (MinHash).** A pool item is dropped when its word-5-gram Jaccard with any evaluation item is 0.8 or more, whatever the gold. The evaluation side is the public test or validation split of every source, MMLU-Pro, BBH and the frozen v3 splits. It catches, for example, MATH train problems that appear word for word in MMLU-Pro, and BoolQ passages that appear in both BoolQ train and validation.
5. **Pool near-duplicates (MinHash)**, with the v3 rule: Jaccard 0.8 or more and the same gold. v3 rows come first, so they are the ones kept.
6. **Paraphrases (embeddings).** `all-MiniLM-L6-v2`, run with onnxruntime on CPU. A pool item is dropped when its cosine with an evaluation item is 0.93 or more with the same gold, or 0.97 or more with any gold; or when its cosine with an earlier pool item is 0.95 or more with the same gold. Templated text is exempt (our generators, the v3 procedural genres, bev states and ProofWriter theories), because there the template is shared by design and the answer turns on the numbers, names or facts that embeddings blur.
7. **Trim to quota**, stratified again.

Every dedup step compares the question plus its sorted options (`loaders_v4.dedup_text`). A first build compared the question alone, as v3 did, and that wrongly matched PIQA goals such as "Goal: shovel" that repeat with different solutions, and bev headline tests that share one framing sentence and differ only in the two headlines.

A finding about v3 from that first build: comparing the question alone, 3 groups of bev click-through items (150 rows) have identical question text in v3 train and v3 test with different gold. The options differ, so they are not copies, but the stem gives no way to tell them apart. Worth a sentence in the data section of the paper.

All dedup runs before any split is assigned.

## Splits

- **ood_v4** is held out whole:
  - held-out sources: StrategyQA (multi-hop yes/no) and FOLIO (expert-written first-order logic; its skill, deduction, is seen in training through ProofWriter and LogiQA, so it tests a new source with a known skill);
  - held-out skill: constraint solving, which only the logic-grid generator produces.
- **test_v4**: a stratified slice of every other new source (120 items, or a fifth of the source if smaller) and of every new generator (100 items).
- **pool**: everything else, including the v3 sft and rl rows. Phase 3 profiles it and picks the final sft, rl and val sets by the mix rules of plan 1.1.
- The v3 test, val, OOD and hard-OOD sets are unchanged.

`data/kwtfs/v4/MANIFEST.sha256` holds the sha256 of every output file; the same hashes are in the report.

## Expected mode: a planning prior, not a label

`meta.expected_mode` is `fast`, `boundary` or `cot`. It comes from the source register and the generator knobs, for example: ProofWriter depth 0 is `fast`, depths 1-2 `boundary`, depth 3 and up `cot`; MATH levels 1-2 are `boundary` and 3-5 `cot`. It exists only so we can check that the planned mix is near one third each before spending money on profiling. Phase 3 replaces it with measured labels on every model size and should report how often the prior was right, per source and per size.

## What Phase 3 needs from this phase

- The inputs: `pool.jsonl`, `test_v4.jsonl` and `ood_v4.jsonl`. Profile all three on Qwen3-0.6B, 1.7B, 4B and 8B. The frozen v3 files come from GCS as before.
- The frozen v3 files on GCS should be checked against `v3_frozen_rebuilt.jsonl`: the ids and gold must match. This session could not reach GCS, so the check has not been run.
- Profiling cost: the items with options (`with_options` in the report) need three modes; the rest are numeric and need two. The prompt-length tail is short (see `over_rl_448_tokens` in the report).
- Yes/no balance: the generators are exactly balanced, but BoolQ and StrategyQA lean towards "yes" upstream. Rebalance when selecting, or report it.
- The plan 1.7 contamination check (option shuffling and light paraphrase on the base model) is still to do. It needs a model, so it belongs with the Phase 3 pilot.
- The per-source signal audit (plan 0.6) and the 1.1 mix rules decide the final selection. The fast-mode anchors (PIQA, Social IQa, HellaSwag) are expected to be mostly ties; the 15% cap on pure ties will bind there first.
