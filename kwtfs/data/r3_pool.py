"""R3: a 4B RL pool with a much larger share of fast-clear items.

At the validated stopping step (25) the regret reward (E3b) beats the outcome-only
reward (E2) at 1.7B and 8B but not at 4B. The 4B RL pool has the fewest items
where a fast mode is clearly best (13% of rl_4B.jsonl, against 36% at 1.7B and
22% at 8B). R3 rebuilds the 4B RL pool so that about a third of it is fast-clear
at 4B and changes nothing else: the same SFT start, the same 5,542 prompts, the
same labels (kwtfs.data.labels on the 4B profile) and the same cross-fitted MiniLM
probe procedure as select_v4.

    # 1. new generator items to profile (CPU)
    python -m kwtfs.data.r3_pool candidates --items full_ladder.jsonl --pool-profiles 4B.jsonl \
        --out runs/r3/candidates.jsonl --report docs/data/r3_candidates.json
    # 2. 4B profiles of the candidates: scripts/gpu_profile_vm.sh on a spot L4
    # 3. the pool, its utilities and the report (CPU)
    python -m kwtfs.data.r3_pool build --items full_ladder.jsonl --pool train_pool.jsonl \
        --rl rl_4B.jsonl --profiles 4B.jsonl runs/r3/profile_4B.jsonl \
        --candidates runs/r3/candidates.jsonl --embed-cache embeddings_cache.npz \
        --out runs/r3/rl_4B_r3.jsonl --report docs/data/r3_pool.json

Definitions (select_v4.item_stats, 4B profile): an item is fast-clear when a fast
mode (jev or direct) has the best utility, beats the runner-up by at least 0.05
and the even and odd sample halves agree; cot-clear likewise for cot; the rest is
contested.

Candidates. Generators from kwtfs.data.generators that build_v4 put in the pool
(not the held-out gen-logicgrid and gen-tracking), at indices above those build_v4
used, so every item is new. Two arms:
- easy: the generators' own easy end (build_v4.expected_mode == "fast"), 40 items
  per generator. In the v4 4B profiles only about 1% of these pool items are
  fast-clear: at 4B, cot is also right on them and short, so the modes tie.
- yield: the generator cells (knob settings) with the highest fast-clear rate at
  4B in the v4 pool profiles (shrunk towards the generator's rate, prior weight 10;
  rate >= 0.15 and >= 8 profiled items), up to PER_CELL items each.
Checks as in build_v4 (schema.problems_v4, the 448-token cot prompt limit, MinHash
B5 against every evaluation and validation split with dedup.contaminated_mixed,
then pool near-duplicates with dedup.dedup against the whole v4 pool). The semantic
pass (B6) exempts generated items, as in build_v4.

Pool (build). Target 5,542 prompts, a third (1,847) fast-clear at 4B:
1. fast-clear items already in rl_4B.jsonl, and fast-clear pool items select_v4
   did not take (prompt <= 448 tokens, the select_v4 RL rule);
2. new generator items that are fast-clear at 4B, those whose winning fast mode is
   right on at least half the samples first ("fast-solvable"), interleaved across
   cells by hashed id, up to the target;
3. the rest of the pool: the non-fast items of rl_4B.jsonl, sampled by hashed id
   within source x class (cot-clear, contested) in proportion, so the non-fast part
   keeps its old mix.
No SFT item enters the RL pool, and no item that near-copies an evaluation or
validation item (val_r1 rule; in the v4 pool, the few R1 found). Labels: labels.label on the 4B profile (soft jev).
Utilities: mode_value.annotate with MiniLM features over the SFT items plus the new
RL items (5 folds, seed 0), exactly as select_v4 does over its SFT + RL items.
The build first reruns that procedure on the original SFT + RL items and checks it
reproduces the utilities in rl_4B.jsonl.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib

import numpy as np

from kwtfs.data import build_v4, dedup, generators, schema, select_v4

TARGET = 5542
FAST_SHARE = 1 / 3
PER_CELL = 200
EASY_PER_GEN = 40
MIN_RATE, MIN_N, PRIOR = 0.15, 8, 10
POOL_GENERATORS = tuple(g for g in generators.GENERATORS if g not in build_v4.HELDOUT_GENERATORS)
EVAL_SPLITS = ("test", "ood", "ood_hard", "test_v4", "ood_v4", "val_v4", "val")
EXTRA = 4000  # new indices generated per generator loop cell, before sampling
SKIP_KNOBS = ("days", "diff", "k")  # free values inside a cell, not knobs


def _h(s: str) -> str:
  return hashlib.sha1(s.encode()).hexdigest()


def cell(it) -> tuple:
  return (it.source, it.domain) + tuple(sorted(
      (k, v) for k, v in it.difficulty.items() if k not in SKIP_KNOBS))


def index_of(it) -> int:
  return int(it.id.rsplit("-", 1)[1])


def interleave(ids, key) -> list:
  """Hashed order inside each group; groups interleave by fractional rank."""
  groups = collections.defaultdict(list)
  for i in ids:
    groups[key(i)].append(i)
  ranked = []
  for members in groups.values():
    members.sort(key=_h)
    ranked += [((k + 0.5) / len(members), _h(i), i) for k, i in enumerate(members)]
  return [i for *_, i in sorted(ranked)]


def mix(ids, stats, items) -> dict:
  n = len(ids) or 1
  cls = collections.Counter(stats[i]["cls"] for i in ids)
  best = collections.Counter(stats[i]["best"] for i in ids)
  return {"n": len(ids),
          "class_share": {c: round(cls[c] / n, 3) for c in ("fast", "cot", "contested")},
          "label_share": {m: round(best[m] / n, 3) for m in ("jev", "direct", "cot")},
          "fast_label_share": {m: round(sum(stats[i]["cls"] == "fast" and stats[i]["best"] == m
                                            for i in ids) / n, 3) for m in ("jev", "direct")},
          "open_answer_share": round(sum(not items[i].options for i in ids) / n, 3),
          "source_share": {k: round(v / n, 3) for k, v in collections.Counter(
              items[i].source for i in ids).most_common()},
          "skill_share": {k: round(v / n, 3) for k, v in collections.Counter(
              items[i].skill for i in ids).most_common()}}


# -- candidates ---------------------------------------------------------------------

def cmd_candidates(args) -> None:
  items = {it.id: it for it in schema.read(args.items)}
  prof = select_v4.load_profiles(args.pool_profiles)
  stats = {i: select_v4.item_stats(prof[i]) for i in items if i in prof}
  gen_pool = [i for i, it in items.items() if it.split == "pool" and it.source in POOL_GENERATORS
              and i in stats]
  by_cell = collections.defaultdict(lambda: [0, 0])
  by_gen = collections.defaultdict(lambda: [0, 0])
  for i in gen_pool:
    f = stats[i]["cls"] == "fast"
    for d, k in ((by_cell, cell(items[i])), (by_gen, items[i].source)):
      d[k][0] += 1; d[k][1] += f
  rate = {}
  for k, (n, f) in by_cell.items():
    p0 = by_gen[k[0]][1] / by_gen[k[0]][0]
    rate[k] = (f + PRIOR * p0) / (n + PRIOR)
  chosen_cells = {k for k, r in rate.items() if r >= MIN_RATE and by_cell[k][0] >= MIN_N}

  tok = build_v4._tokenizer()  # pylint: disable=protected-access
  known = set(items)
  fresh, drops = [], collections.Counter()
  for g in POOL_GENERATORS:
    base = build_v4.GEN_PER_CELL[g]
    for it in generators.GENERATORS[g](base + EXTRA):
      if index_of(it) < base or it.id in known:
        continue
      it.meta["expected_mode"] = build_v4.expected_mode(it)
      fresh.append(it)
  arms = {}
  sel = []
  per_cell = collections.Counter()
  easy_n = collections.Counter()
  for it in sorted(fresh, key=lambda x: _h(x.id)):
    k = cell(it)
    if k in chosen_cells and per_cell[k] < PER_CELL:
      per_cell[k] += 1; arms[it.id] = "yield"; sel.append(it)
    elif it.meta["expected_mode"] == "fast" and easy_n[it.source] < EASY_PER_GEN:
      easy_n[it.source] += 1; arms[it.id] = "easy"; sel.append(it)
  ok = []
  for it in sel:
    if schema.problems_v4(it):
      drops["schema"] += 1
    else:
      ok.append(it)
  n_tok = build_v4.prompt_tokens(ok, tok)
  for it in ok:
    it.meta["prompt_tokens"] = n_tok[it.id]
  drops["long_prompt"] = sum(n_tok[it.id] > build_v4.MAX_PROMPT_TOKENS for it in ok)
  ok = [it for it in ok if n_tok[it.id] <= build_v4.MAX_PROMPT_TOKENS]
  # B5: evaluation and validation side, then near-duplicates of the v4 pool
  evals = [it for it in items.values() if it.split in EVAL_SPLITS]
  hits = dedup.contaminated_mixed(ok, evals, key=build_v4.loaders_v4.dedup_text)
  drops["eval_minhash"] = len(hits)
  ok = [it for it in ok if it.id not in hits]
  pool = [it for it in items.values() if it.split == "pool"]
  kept, dropped = dedup.dedup(pool + ok, key=build_v4.loaders_v4.dedup_text)
  new_drop = {i: j for i, j in dropped.items() if i in arms}
  drops["pool_minhash"] = len(new_drop)
  ok = [it for it in ok if it.id not in new_drop]
  for it in ok:
    it.split = "pool"
    it.meta["r3_arm"] = arms[it.id]
  path = pathlib.Path(args.out)
  path.parent.mkdir(parents=True, exist_ok=True)
  schema.write(path, sorted(ok, key=lambda x: (len(x.question), x.id)))
  rep = {"spec": "kwtfs/data/r3_pool.py", "generators": list(POOL_GENERATORS),
         "cells": [{"cell": list(map(str, k)), "pool_n": by_cell[k][0],
                    "pool_fast": by_cell[k][1], "rate_shrunk": round(rate[k], 3),
                    "candidates": sum(arms.get(it.id) == "yield" and cell(it) == k for it in ok)}
                   for k in sorted(chosen_cells, key=lambda k: -rate[k])],
         "easy_pool_fast_rate": {g: round(np.mean([stats[i]["cls"] == "fast" for i in gen_pool
                                                   if items[i].source == g and
                                                   items[i].meta.get("expected_mode") == "fast"]
                                                  or [0]), 3) for g in POOL_GENERATORS},
         "selected": len(sel), "drops": dict(drops), "written": len(ok),
         "by_arm": dict(collections.Counter(it.meta["r3_arm"] for it in ok)),
         "by_source": dict(collections.Counter(it.source for it in ok)),
         "eval_hits_examples": sorted(hits.items())[:10],
         "pool_dup_examples": sorted(new_drop.items())[:10],
         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
  pathlib.Path(args.report).write_text(json.dumps(rep, indent=1))
  print(json.dumps({k: rep[k] for k in ("selected", "drops", "written", "by_arm", "by_source")},
                   indent=1))
  print(f"{len(chosen_cells)} yield cells")


# -- build --------------------------------------------------------------------------

def overlap(a, b) -> dict:
  ids = {it.id for it in a} & {it.id for it in b}
  hits = dedup.contaminated_mixed(a, b, key=build_v4.loaders_v4.dedup_text)
  exact = sum(j == 1.0 for _, j in hits.values())
  return {"shared_ids": len(ids), "exact": exact, "near": len(hits) - exact,
          "hits": sorted(set(hits) | ids)}


def annotate(items, prof, train_ids, rl_ids, val_ids, embed_cache):
  from kwtfs import mode_value  # pylint: disable=g-import-not-at-top
  from kwtfs.data import semantic  # pylint: disable=g-import-not-at-top
  feat_ids = sorted(train_ids) + sorted(val_ids)
  embed = semantic.CachedEmbedder(semantic.Embedder(), embed_cache)
  H = embed([build_v4.loaders_v4.dedup_text(items[i]) for i in feat_ids]).astype(np.float32)
  train_idx = set(range(len(train_ids)))
  val_idx = set(range(len(train_ids), len(feat_ids)))
  util = mode_value.annotate(H, feat_ids, prof, train_idx, set(rl_ids))
  model = mode_value.fit(H, feat_ids, prof, train_idx)
  rep = mode_value.evaluate(model, H, feat_ids, prof, val_idx, items)
  rep.pop("probe_mode_share", None)
  return util, rep


def cmd_build(args) -> None:
  items = {it.id: it for it in schema.read(args.items)}
  cands = {it.id: it for it in schema.read(args.candidates)}
  assert not set(cands) & set(items)
  items.update(cands)
  prof = {}
  for p in args.profiles:  # later files add the new items (and would replace rows)
    prof.update(select_v4.load_profiles(p))
  stats = {i: select_v4.item_stats(prof[i]) for i in items if i in prof}
  pool_rows = [json.loads(line) for line in open(args.pool, encoding="utf-8")]
  split = {r["id"]: r["split"] for r in pool_rows}
  sft = sorted(i for i, s in split.items() if s == "sft")
  old_rl_rows = [json.loads(line) for line in open(args.rl, encoding="utf-8")]
  old_rl = [r["id"] for r in old_rl_rows]
  assert set(old_rl) == {i for i, s in split.items() if s == "rl"}
  val_ids = [i for i, it in items.items() if it.split == "val_v4" and i in prof]

  from huggingface_hub import hf_hub_download  # pylint: disable=g-import-not-at-top
  from tokenizers import Tokenizer  # pylint: disable=g-import-not-at-top
  from kwtfs import format as fmt  # pylint: disable=g-import-not-at-top
  tok = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-1.7B", "tokenizer.json"))
  rl_tokens = lambda it: len(tok.encode(
      fmt.chat_prompt(fmt.render_question(it.question, it.options), "auto")).ids)

  # items that near-copy an evaluation or validation item (val_r1 rule) never enter the pool;
  # in the v4 pool these are the few R1 found (letter counts, a QuaRTz flip twin)
  by_split = collections.defaultdict(list)
  for it in items.values():
    by_split[it.split].append(it)
  maybe = [it for i, it in items.items() if i in stats and (
      i in cands or (it.split == "pool" and split.get(i) != "sft"))]
  excluded = {s: overlap(maybe, by_split[s])["hits"] for s in EVAL_SPLITS}
  banned = {i for v in excluded.values() for i in v}

  is_fast = lambda i: stats[i]["cls"] == "fast" and i not in banned
  n_fast = round(FAST_SHARE * args.target)
  fast_old = [i for i in old_rl if is_fast(i)]
  fast_unsel = [i for i, it in items.items() if it.split == "pool" and i not in split
                and i not in cands and i in stats and is_fast(i)
                and rl_tokens(it) <= select_v4.MAX_PROMPT_TOKENS]
  new_ok = [i for i in cands if i in stats and rl_tokens(items[i]) <= select_v4.MAX_PROMPT_TOKENS]
  fast_new_all = [i for i in new_ok if is_fast(i)]

  def p_best(i):
    return select_v4.labels.utilities(prof[i])[stats[i]["best"]]["p"]

  solvable = [i for i in fast_new_all if p_best(i) >= 0.5]
  other = [i for i in fast_new_all if p_best(i) < 0.5]
  want_new = max(0, n_fast - len(fast_old) - len(fast_unsel))
  key = lambda i: cell(items[i])
  fast_new = (interleave(solvable, key) + interleave(other, key))[:want_new]
  fast = fast_old + fast_unsel + fast_new
  # the rest: non-fast items of the old RL pool, in proportion within source x class
  rest_pool = [i for i in old_rl if stats[i]["cls"] != "fast" and i not in banned]
  n_rest = args.target - len(fast)
  rest = interleave(rest_pool, lambda i: (items[i].source, stats[i]["cls"]))[:n_rest]
  new_rl = sorted(fast + rest, key=_h)
  assert len(new_rl) == args.target == len(set(new_rl)), len(new_rl)
  assert not set(new_rl) & set(sft)

  # overlap checks (val_r1 rule) against every evaluation and validation split and the SFT items
  rl_items = [items[i] for i in new_rl]
  checks = {s: overlap(rl_items, by_split[s]) for s in EVAL_SPLITS}
  checks["sft"] = overlap(rl_items, [items[i] for i in sft])
  bad = sorted({i for s, r in checks.items() if s != "sft" for i in r["hits"]})
  if bad:
    raise SystemExit(f"RL items overlap evaluation/validation splits: {bad[:10]}")
  # within the new pool: near-duplicates under the v3 rule (same gold)
  _, within = dedup.dedup(sorted(rl_items + [items[i] for i in sft], key=lambda it: _h(it.id)),
                          key=build_v4.loaders_v4.dedup_text)

  # utilities: rerun select_v4's procedure on the original pool first (must reproduce rl_4B)
  util_old, probe_old = annotate(items, prof, sorted(sft + old_rl), old_rl, val_ids,
                                 args.embed_cache)
  diffs = [abs(r["utilities"][m] - util_old[r["id"]][m]) for r in old_rl_rows
           for m in r.get("utilities", {})]
  repro = round(float(max(diffs)), 6)
  util, probe = annotate(items, prof, sorted(sft + new_rl), new_rl, val_ids, args.embed_cache)

  out = pathlib.Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  with open(out, "w", encoding="utf-8") as fh:
    for i in new_rl:
      it = items[i]
      it.split = "rl"
      rec = json.loads(it.to_json())
      rec["label"] = select_v4.labels.label(select_v4.labels.utilities(prof[i]))
      rec["utilities"] = util[i]
      fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

  seen = lambda ids, n: sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:n]
  origin = {**{i: "old_rl" for i in fast_old}, **{i: "pool_unselected" for i in fast_unsel},
            **{i: "generator_new" for i in fast_new}, **{i: "old_rl" for i in rest}}
  pick = lambda ids: collections.Counter(max(util[i], key=util[i].get) for i in ids)
  rep = {
      "spec": "kwtfs/data/r3_pool.py", "target": args.target, "fast_target": n_fast,
      "fast": {"old_rl": len(fast_old), "pool_unselected": len(fast_unsel),
               "generator_new": len(fast_new), "generator_new_available": len(fast_new_all),
               "generator_new_solvable_available": len(solvable),
               "generator_new_solvable_used": sum(p_best(i) >= 0.5 for i in fast_new),
               "fast_mode_p_at_least_half": {
                   k: round(float(np.mean([p_best(i) >= 0.5 for i in v])), 3)
                   for k, v in (("old_rl", fast_old), ("pool_unselected", fast_unsel),
                                ("generator_new", fast_new)) if v}},
      "excluded_eval_overlap": {s: v for s, v in excluded.items() if v},
      "excluded_from_old_rl": sorted(banned & set(old_rl)),
      "rest_from_old_rl": len(rest), "old_rl_dropped": len(set(old_rl) - set(new_rl)),
      "candidates": {"profiled": sum(i in stats for i in cands), "n": len(cands),
                     "by_arm": {a: {"n": sum(c.meta["r3_arm"] == a for c in cands.values()),
                                    "profiled": sum(c.meta["r3_arm"] == a and c.id in stats
                                                    for c in cands.values()),
                                    "fast_clear": sum(c.meta["r3_arm"] == a and c.id in stats and
                                                      is_fast(c.id) for c in cands.values())}
                                for a in ("easy", "yield")},
                     "mix": mix([i for i in cands if i in stats], stats, items)},
      "before": mix(old_rl, stats, items), "after": mix(new_rl, stats, items),
      "before_first_200_prompts": mix(seen(old_rl, 200), stats, items),
      "after_first_200_prompts": mix(seen(new_rl, 200), stats, items),
      "before_first_100_prompts": mix(seen(old_rl, 100), stats, items),
      "after_first_100_prompts": mix(seen(new_rl, 100), stats, items),
      "origin_after": dict(collections.Counter(origin[i] for i in new_rl)),
      "overlap": {s: {k: v for k, v in r.items() if k != "hits"} for s, r in checks.items()},
      "near_duplicates_within_sft_plus_rl": len(within),
      "near_duplicate_examples": sorted(within.items())[:10],
      "probe": {"original_pool": probe_old, "r3_pool": probe,
                "original_reproduces_rl_4B_max_abs_diff": repro,
                "rl_argmax_share_before": {m: round(sum(
                    max(r["utilities"], key=r["utilities"].get) == m for r in old_rl_rows)
                    / len(old_rl), 3) for m in ("jev", "direct", "cot")},
                "rl_argmax_share_after": {m: round(c / len(new_rl), 3)
                                          for m, c in pick(new_rl).items()}},
      "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
  }
  pathlib.Path(args.report).write_text(json.dumps(rep, indent=1))
  print(json.dumps({k: rep[k] for k in ("fast", "rest_from_old_rl", "origin_after",
                                        "near_duplicates_within_sft_plus_rl")}, indent=1))
  for k in ("before", "after", "before_first_200_prompts", "after_first_200_prompts"):
    print(k, rep[k]["class_share"], rep[k]["label_share"])
  print("probe repro", repro, "router", probe_old["router_utility"], probe["router_utility"])


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("cmd", choices=["candidates", "build"])
  ap.add_argument("--items", default="data/kwtfs/v4/full_ladder.jsonl")
  ap.add_argument("--pool-profiles", help="candidates: the v4 4B profile")
  ap.add_argument("--profiles", nargs="+", help="build: v4 4B profile, then the R3 one")
  ap.add_argument("--pool", default="data/kwtfs/v4/train/train_pool.jsonl")
  ap.add_argument("--rl", default="data/kwtfs/v4/train/rl_4B.jsonl")
  ap.add_argument("--candidates")
  ap.add_argument("--embed-cache", default="data/kwtfs/v4/embeddings_cache.npz")
  ap.add_argument("--target", type=int, default=TARGET)
  ap.add_argument("--out", required=True)
  ap.add_argument("--report", required=True)
  args = ap.parse_args()
  (cmd_candidates if args.cmd == "candidates" else cmd_build)(args)


if __name__ == "__main__":
  main()
