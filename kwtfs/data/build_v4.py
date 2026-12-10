"""Build the v4 candidate pool: stages B1-B6 of docs/v4-data-plan.md. CPU only, no model.

    python -m kwtfs.data.register --fetch      # B1-B2: register, pinned downloads, hashes
    python -m kwtfs.data.build_v4              # B3-B6 and split planning: data/kwtfs/v4/*

Stages and where they happen (each one's drops are counted per source in the report):
- v3 rebuild: the v3 items exactly as v3 built them (kwtfs.data.build, seed 0;
  the v3 512-token drop; docs/data/audit_decisions.json) and the v3 hard OOD.
  The v3 test, val, OOD and hard-OOD rows are frozen: written in the v3 row format
  to v3_<split>.jsonl, kept out of the pool, and put on the evaluation side of
  B5/B6. The v3 sft and rl rows enter the v4 pool with their v3 ids.
- B1 register: data/kwtfs/v4/sources_v4.json (kwtfs.data.register plus row counts).
- B3 normalise: loaders_v4 for every accepted source, a GSM8K top-up of train rows
  v3 did not use, and the generators; schema.problems_v4 on every row; MATH is
  limited to levels 1-3 (data plan 4.2). Output pool_raw.jsonl.
- B4 length: render the cot profiling prompt with the Qwen3 tokenizer and drop
  items over 448 tokens, the RL budget, so nothing is profiled that RL cannot use.
  This applies to the v3 sft/rl rows too; the frozen v3 eval sets are untouched.
- sample: stratified to per-source quotas, with 10% headroom for later drops.
- B5 MinHash: drop pool items whose word-5-gram Jaccard with any evaluation item
  is >= 0.8 (whatever the gold: stricter than the plan's same-gold rule for the
  train/eval line), then pool near-duplicates with the v3 rule (Jaccard >= 0.8
  and the same gold). Every comparison uses the question plus its sorted options
  (loaders_v4.dedup_text), with a stem-only pass where one side has no options.
  Output pool_dedup.jsonl.
- B6 semantic: sentence embeddings; a pair at or above semantic.THRESHOLD (0.85)
  is a duplicate when the review rule agrees (semantic.duplicate_rule: same gold,
  same numbers, and for passage items a matching question line). The threshold
  and the rule were set on 200 hand-checked pairs (docs/data/semantic_handcheck.json);
  each build also writes a fresh 200-pair band sample (semantic_calibration.json).
- trim to quota, then splits: ood_v4 = whole held-out sources (StrategyQA, FOLIO)
  and whole held-out generators (logic grids, object tracking), fixed before any
  profiling; test_v4 (about 1,500) and val_v4 (about 600), stratified by source and
  skill; the rest stays "pool" for Phase 3 to label and select from.

All dedup runs before any split is assigned. Nothing here runs a model or sets a
mode label: meta.expected_mode is a planning prior from the register and the
generator knobs, never a label.
"""

from __future__ import annotations

import argparse
import collections
import copy
import dataclasses
import hashlib
import json
import pathlib
import random
import time

from kwtfs.data import (build, dedup, generators, loaders_v4, register, schema, semantic,
                        sources)

OUT = sources.ROOT / "data" / "kwtfs" / "v4"
DOCS = sources.ROOT / "docs" / "data"
SEED = 0
V3_PROMPT_TOKENS = 512  # v3's own drop (kwtfs.data.build.drop_long), for the v3 rebuild
MAX_PROMPT_TOKENS = 448  # B4: the GRPO max_prompt_length, applied to the cot prompt
TOKENIZER = ("Qwen/Qwen3-1.7B", "tokenizer.json")  # the tokenizer v3 used
MATH_MAX_LEVEL = 3  # data plan 4.2

# Items kept per source after cleaning (before splits). None = all usable rows.
QUOTAS = {  # sized so the candidate pool lands inside the plan's 30-40k
    "svamp": None, "mawps": None, "math": None, "strategyqa": None, "boolq": 2000,
    "piqa": 1000, "siqa": 1000, "winogrande": 1500, "hellaswag": 1000, "quartz": 1000,
    "logiqa": 1500, "proofwriter": 2200, "folio": None, "sciq": 1000, "numglue": None,
    "gsm8k-topup": 800,
}
GEN_PER_CELL = {  # items per knob cell, sized so each family lands near 0.7-1.4k
    "gen-date": 100, "gen-count": 120, "gen-sort": 80, "gen-units": 100,
    "gen-multicompare": 120, "gen-logicgrid": 120, "gen-tracking": 160,
    "gen-compare": 15, "gen-arith": 36,
}
HELDOUT_SOURCES = ("strategyqa", "folio")
HELDOUT_GENERATORS = ("gen-logicgrid", "gen-tracking")  # constraint solving, object tracking
TEST_V4 = {"source": 80, "generator": 60}  # about 1,500 in all
VAL_V4 = {"source": 30, "generator": 25}  # about 600 in all
V3_FIELDS = ("id", "source", "licence", "genre", "domain", "question", "options", "gold",
             "answer_type", "difficulty", "split", "meta")


# -- tokens ----------------------------------------------------------------------

def _tokenizer():
  from huggingface_hub import hf_hub_download  # pylint: disable=g-import-not-at-top
  from tokenizers import Tokenizer  # pylint: disable=g-import-not-at-top
  return Tokenizer.from_file(hf_hub_download(*TOKENIZER, token=register._token()))  # pylint: disable=protected-access


def prompt_tokens(items, tok, modes=("cot",)) -> dict[str, int]:
  from kwtfs.data import profile  # pylint: disable=g-import-not-at-top
  out = {}
  for mode in modes:
    texts = [profile.prompt(it, mode) for it in items]
    for it, enc in zip(items, tok.encode_batch(texts)):
      out[it.id] = max(out.get(it.id, 0), len(enc.ids))
  return out


# -- v3 --------------------------------------------------------------------------

def v3_json(it) -> str:
  """A row in the v3 format: the v3 fields in v3 order plus the provenance hash."""
  d = dataclasses.asdict(it)
  return json.dumps({**{k: d[k] for k in V3_FIELDS}, "hash": it.provenance_hash},
                    ensure_ascii=False)


def v3_items(tok):
  """v3 exactly as v3 built it. Returns (all v3 rows, hard OOD, frozen copies, info)."""
  items, _ = build.build(seed=SEED)
  n = prompt_tokens(items, tok, ("cot", "think"))
  long_ids = {i for i, k in n.items() if k > V3_PROMPT_TOKENS}
  items = [it for it in items if it.id not in long_ids]
  dec = json.loads((DOCS / "audit_decisions.json").read_text(encoding="utf-8"))
  kept = []
  for it in items:
    if it.id in dec["drop"]:
      continue
    if it.id in dec["fix_gold"]:
      it.meta["gold_before_audit"] = it.gold
      it.gold = dec["fix_gold"][it.id]["gold"]
    kept.append(it)
  hard = build.hard_ood()
  frozen = {s: [copy.deepcopy(it) for it in kept if it.split == s] for s in ("test", "val", "ood")}
  frozen["ood_hard"] = [copy.deepcopy(it) for it in hard]
  for it in kept + hard:
    it.meta["v3_split"] = it.split
    it.source_split = "generated" if it.source.startswith("proc-") else "train"
    it.skill = it.skill or _v3_skill(it)
  return kept, hard, frozen, {"v3_long_prompt_dropped": len(long_ids),
                              "audit_dropped": len(dec["drop"]),
                              "audit_fixed": len(dec["fix_gold"])}


def _v3_skill(it) -> str:
  return {
      "decision": "decision", "compare": "comparison", "rubric": "rule-application",
      "knowledge": "recall", "wordproblem": "multi-step-arithmetic",
  }.get(it.genre, "arithmetic" if it.difficulty.get("steps", 1) <= 1 else "multi-step-arithmetic")


def gsm8k_topup(v3_used: set[str]) -> list[schema.Item]:
  out = []
  for it in sources.gsm8k():
    if it.id in v3_used:
      continue
    it.skill, it.source_split, it.lang = "multi-step-arithmetic", "train", "en"
    it.meta["v4_topup"] = True
    out.append(it)
  return out


# -- expected mode (a planning prior, never a label) -----------------------------

def expected_mode(it) -> str:
  """fast | boundary | cot: where we expect the item to sit, from source and knobs."""
  s, d = it.source, it.difficulty
  if s in ("piqa", "siqa", "hellaswag", "arc", "openbookqa", "commonsenseqa", "bev-decision",
           "boolq", "proc-compare", "sciq"):
    return "fast"
  if s in ("gsm8k", "folio", "aqua_rat"):
    return "cot"
  if s == "math":
    return "boundary" if d.get("level", 5) <= 2 else "cot"
  if s == "proofwriter":
    q = d.get("qdep", 0)
    return "fast" if q == 0 else "boundary" if q <= 2 else "cot"
  if s == "proc-arith":
    return "fast" if d.get("steps", 1) == 1 and d.get("digits", 1) <= 2 else (
        "cot" if d.get("steps", 1) >= 3 else "boundary")
  if s == "proc-rubric":
    return "fast" if d.get("depth") == 1 else "boundary"
  if s == "gen-date":
    return {"small": "fast", "medium": "boundary", "large": "cot"}[d["span"]] if d.get(
        "steps", 1) == 1 else ("boundary" if d["span"] == "small" else "cot")
  if s == "gen-count":
    k = d.get("length", d.get("mentions"))
    return "fast" if k in (1, 3) else "boundary" if k in (4, 6) else "cot"
  if s == "gen-sort":
    k = d.get("length", d.get("people"))
    return "fast" if k == 3 else "boundary" if k in (4, 5) else "cot"
  if s == "gen-units":
    if "gap" in d:
      return "fast" if d["gap"] == "large" else "boundary"
    return "fast" if d["hops"] == 1 and not d["decimals"] else "cot" if d["hops"] == 3 else "boundary"
  if s == "gen-multicompare":
    return "fast" if d["gap"] == "large" and d["steps"] == 1 else (
        "cot" if d["gap"] == "tiny" and d["steps"] >= 2 else "boundary")
  if s == "gen-logicgrid":
    return "boundary" if d["people"] == 3 and d["style"] == "direct" else "cot"
  if s == "gen-tracking":
    return "fast" if d["swaps"] <= 2 else "boundary" if d["swaps"] == 3 else "cot"
  if s == "gen-compare":
    if d["gap"] == "large" and d["digits"] <= 4:
      return "fast"
    return "cot" if d["gap"] == "tiny" and d["digits"] >= 6 else "boundary"
  if s == "gen-arith":
    return "fast" if d["steps"] == 1 else "boundary" if d["steps"] == 2 else "cot"
  return "boundary"  # svamp, mawps, numglue, winogrande, quartz, logiqa, strategyqa


# -- sampling ----------------------------------------------------------------------

def _strata(it) -> tuple:
  d = it.difficulty
  return (it.domain, it.skill, d.get("level"), d.get("qdep"), d.get("steps"), d.get("span"),
          d.get("length"), d.get("people"), d.get("hops"), d.get("gap"), d.get("swaps"),
          d.get("digits"), d.get("type"))


def stratified(items, n, seed):
  """Round-robin over strata, so rare difficulty levels survive the quota."""
  if n is None or len(items) <= n:
    return list(items)
  by = collections.defaultdict(list)
  for it in items:
    by[_strata(it)].append(it)
  rng = random.Random(repr(seed))
  keys = sorted(by, key=repr)
  for k in keys:
    rng.shuffle(by[k])
  rng.shuffle(keys)
  out, i = [], 0
  while len(out) < n:
    for k in keys:
      if i < len(by[k]) and len(out) < n:
        out.append(by[k][i])
    i += 1
  return out


# -- the build ---------------------------------------------------------------------

def run(gen_per_cell=None, semantic_pass: bool = True, log=print):
  gen_per_cell = gen_per_cell or GEN_PER_CELL
  t0 = time.time()
  OUT.mkdir(parents=True, exist_ok=True)
  report = {"seed": SEED, "steps": {}, "notes": [], "spec": "docs/v4-data-plan.md B1-B6"}
  drops = collections.defaultdict(collections.Counter)  # step -> source -> n
  examples = collections.defaultdict(list)
  tok = _tokenizer()

  # v3 rebuild
  v3, v3_hard, frozen, v3_info = v3_items(tok)
  v3_pool = [it for it in v3 if it.split in ("sft", "rl")]
  report["v3"] = {**v3_info, "rebuilt_total": len(v3), "rebuilt_ood_hard": len(v3_hard),
                  "frozen_by_split": {k: len(v) for k, v in frozen.items()},
                  "pool_from_v3_before_b4": len(v3_pool),
                  "v3_reported_total": 12998, "matches_v3_count": len(v3) == 12998}
  log(f"v3 rebuilt: {len(v3)} items (+{len(v3_hard)} hard OOD)")

  # B3 normalise
  loaded: dict[str, list] = loaders_v4.load_train()
  loaded["gsm8k-topup"] = gsm8k_topup({it.id for it in v3})
  for name, fn in generators.GENERATORS.items():
    loaded[name] = fn(gen_per_cell[name])
  report["loaded"] = {k: len(v) for k, v in loaded.items()}
  for k in list(loaded):
    ok = []
    for it in loaded[k]:
      p = schema.problems_v4(it)
      if p:
        drops["schema"][k] += 1
        if len(examples["schema"]) < 20:
          examples["schema"].append({"id": it.id, "problems": p})
      elif it.source == "math" and it.difficulty.get("level", 0) > MATH_MAX_LEVEL:
        drops["math_level_4_5"][k] += 1
      else:
        ok.append(it)
    loaded[k] = ok
  schema.write(OUT / "pool_raw.jsonl", [it for v in loaded.values() for it in v])
  log(f"B3: {sum(map(len, loaded.values()))} usable rows")

  # B4 length (cot prompt, 448 tokens), v3 sft/rl rows included
  for k in list(loaded):
    n = prompt_tokens(loaded[k], tok)
    for it in loaded[k]:
      it.meta["prompt_tokens"] = n[it.id]
    drops["long_prompt"][k] += sum(n[it.id] > MAX_PROMPT_TOKENS for it in loaded[k])
    loaded[k] = [it for it in loaded[k] if n[it.id] <= MAX_PROMPT_TOKENS]
  n = prompt_tokens(v3_pool, tok)
  for it in v3_pool:
    it.meta["prompt_tokens"] = n[it.id]
    if n[it.id] > MAX_PROMPT_TOKENS:
      drops["long_prompt"][f"{it.source} (v3 {it.split})"] += 1
  v3_pool = [it for it in v3_pool if n[it.id] <= MAX_PROMPT_TOKENS]

  # sample to quotas, with headroom
  sampled = {}
  for k, items in loaded.items():
    q = QUOTAS.get(k)
    sampled[k] = stratified(items, None if q is None else int(q * 1.1), (SEED, k))
  pool = v3_pool + [it for k in sampled for it in sampled[k]]  # v3 first: kept over copies
  for it in pool:
    it.meta["expected_mode"] = expected_mode(it)
  report["sampled"] = {k: len(v) for k, v in sampled.items()}
  log(f"pool candidates: {len(pool)} ({len(v3_pool)} from v3)")

  # B5 MinHash: eval contamination, then pool near-duplicates
  evals = loaders_v4.eval_items()
  for split, items in frozen.items():
    for it in items:
      evals.append(schema.Item(id=f"EVAL:v3-{split}:{it.id}", source=f"eval:v3-{split}",
                               licence="", genre=it.genre, domain=it.domain,
                               question=it.question, options=list(it.options), gold=it.gold,
                               answer_type="text", split="test", source_split="test"))
  report["eval_side"] = dict(collections.Counter(e.source for e in evals))
  key = loaders_v4.dedup_text
  src = {it.id: it.source for it in pool}
  t = time.time()
  hits = dedup.contaminated_mixed(pool, evals, key=key)
  for pid, (eid, jac) in hits.items():
    drops["eval_minhash"][src[pid]] += 1
    if len(examples["eval_minhash"]) < 40:
      examples["eval_minhash"].append({"pool": pid, "eval": eid, "jaccard": jac})
  pool = [it for it in pool if it.id not in hits]
  # FOLIO is exempt inside the pool: one premise set carries several conclusions by
  # design, and FOLIO is held out whole (it still goes through the eval check above)
  exempt = [it for it in pool if it.source in semantic.POOL_EXEMPT]
  kept, dropped = dedup.dedup([it for it in pool if it.source not in semantic.POOL_EXEMPT],
                              key=key)
  kept += exempt
  for pid, kid in dropped.items():
    drops["pool_minhash"][src[pid]] += 1
    if len(examples["pool_minhash"]) < 40:
      examples["pool_minhash"].append({"dropped": pid, "kept": kid})
  pool = kept
  schema.write(OUT / "pool_dedup.jsonl", pool)
  log(f"B5: {len(hits)} eval hits, {len(dropped)} pool near-dups ({time.time() - t:.0f}s)")

  # B6 semantic
  if semantic_pass:
    t = time.time()
    emb = semantic.CachedEmbedder(semantic.Embedder(), OUT / "embeddings_cache.npz")
    sem, pairs, stats = semantic.paraphrase_drops(pool, evals, emb, text=key)
    sample, table = semantic.calibration_sample(pairs)
    with open(OUT / "semantic_pairs.jsonl", "w", encoding="utf-8") as fh:
      for p in pairs:
        fh.write(json.dumps(p) + "\n")
    report["semantic"] = {**stats, "threshold": semantic.THRESHOLD,
                          "rule": "semantic.duplicate_rule (v2, docs/data/semantic_handcheck.json)",
                          "pool_exempt": list(semantic.POOL_EXEMPT),
                          "pair_floor": semantic.PAIR_FLOOR, "pairs": len(pairs),
                          "exempt": list(semantic.EXEMPT_PREFIXES),
                          "calibration_bands": table, "seconds": round(time.time() - t)}
    report["semantic_calibration_sample"] = sample
    for pid, (oid, cos, kind) in sem.items():
      drops[f"semantic_{kind}"][src[pid]] += 1
      if len(examples[f"semantic_{kind}"]) < 40:
        examples[f"semantic_{kind}"].append({"dropped": pid, "match": oid, "cosine": round(cos, 3)})
    pool = [it for it in pool if it.id not in sem]
    log(f"B6: {len(sem)} dropped ({time.time() - t:.0f}s)")
  else:
    report["notes"].append("semantic pass skipped")

  # trim to quota, then splits
  by_src = collections.defaultdict(list)
  for it in pool:
    by_src["gsm8k-topup" if it.meta.get("v4_topup") else it.source].append(it)
  final = []
  for k, items in by_src.items():
    q = QUOTAS.get(k)
    if k in sampled and q is not None and len(items) > q:
      trimmed = stratified(items, q, (SEED, "trim", k))
      drops["quota_trim"][k] += len(items) - len(trimmed)
      items = trimmed
    final += items
  assign_splits(final)

  report["steps"] = {k: dict(v) for k, v in drops.items()}
  report["examples"] = dict(examples)
  report["final"] = summarise(final)
  report["seconds"] = round(time.time() - t0)
  return final, frozen, report


def assign_splits(items):
  """ood_v4 by whole source / generator; test_v4 and val_v4 stratified slices of every
  other new source and generator; the rest (including v3 sft/rl rows) is 'pool'."""
  by = collections.defaultdict(list)
  for it in items:
    if it.meta.get("v3_split"):
      it.split = "pool"
      continue
    if it.source in HELDOUT_SOURCES:
      it.split, it.meta["ood_v4_kind"] = "ood_v4", "heldout_source"
    elif it.source in HELDOUT_GENERATORS:
      it.split, it.meta["ood_v4_kind"] = "ood_v4", "heldout_generator"
    else:
      it.split = "pool"
      if not it.meta.get("v4_topup"):
        by[it.source].append(it)
  for name, group in sorted(by.items()):
    kind = "generator" if name.startswith("gen-") else "source"
    n_test = min(TEST_V4[kind], len(group) // 5)
    picked = stratified(group, n_test, (SEED, "test_v4", name))
    for it in picked:
      it.split = "test_v4"
    rest = [it for it in group if it.split == "pool"]
    for it in stratified(rest, min(VAL_V4[kind], len(group) // 10), (SEED, "val_v4", name)):
      it.split = "val_v4"


def summarise(items) -> dict:
  c = lambda f: dict(sorted(collections.Counter(f(it) for it in items).items()))  # noqa: E731
  return {
      "total": len(items),
      "by_split": c(lambda it: it.split),
      "by_source": c(lambda it: it.source),
      "by_genre": c(lambda it: it.genre),
      "by_skill": c(lambda it: it.skill),
      "by_expected_mode": c(lambda it: it.meta.get("expected_mode")),
      "by_split_and_expected_mode": c(lambda it: f"{it.split}/{it.meta.get('expected_mode')}"),
      "with_options": sum(bool(it.options) for it in items),
      "open_answer_share": round(sum(not it.options for it in items) / max(1, len(items)), 3),
      "answer_type": c(lambda it: it.answer_type),
      "max_prompt_tokens": max((it.meta.get("prompt_tokens") or 0) for it in items),
      "yes_no_gold": c(lambda it: it.gold if sorted(it.options) == ["no", "yes"] else "-"),
      "largest_source_share": round(max(collections.Counter(
          it.source for it in items if it.split == "pool").values()) / max(1, sum(
              it.split == "pool" for it in items)), 3),
      "by_source_and_expected_mode": c(lambda it: f"{it.source}/{it.meta.get('expected_mode')}"),
  }


def sha256(path: pathlib.Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def write(final, frozen, report):
  OUT.mkdir(parents=True, exist_ok=True)
  files = {f"{s}.jsonl": [it for it in final if it.split == s]
           for s in ("pool", "test_v4", "val_v4", "ood_v4")}
  for name, items in files.items():
    schema.write(OUT / name, items)
  for split, items in frozen.items():  # v3 row format, for a hash check against GCS
    name = f"v3_{split}.jsonl"
    (OUT / name).write_text("".join(v3_json(it) + "\n" for it in items), encoding="utf-8")
    files[name] = items
  manifest = {name: sha256(OUT / name) for name in files}
  (OUT / "MANIFEST.sha256").write_text(
      "".join(f"{h}  {n}\n" for n, h in sorted(manifest.items())))
  report["files"] = {n: {"rows": len(files[n]), "sha256": manifest[n]} for n in files}
  reg_path = register.RAW / "REGISTER.json"
  reg = json.loads(reg_path.read_text()) if reg_path.exists() else {}
  report["source_hashes"] = {k: register.content_hash(k, reg) for k in reg}
  (OUT / "sources_v4.json").write_text(json.dumps({
      s.name: {**dataclasses.asdict(s), "content_hash": register.content_hash(s.name, reg)
               if s.name in reg else None,
               "rows_loaded": report["loaded"].get(s.name),
               "rows_final": report["final"]["by_source"].get(s.name)}
      for s in register.SOURCES.values()}, indent=1))
  (OUT / "build_report_v4.json").write_text(json.dumps(report, indent=1))
  return manifest


def report_markdown(r: dict) -> str:
  """docs/data/v4_build_report.md, generated from build_report_v4.json."""
  f = r["final"]
  out = ["# v4 candidate pool: build report", "",
         "Generated by `python -m kwtfs.data.build_v4` from `data/kwtfs/v4/build_report_v4.json`. "
         "Do not edit by hand.", ""]
  out += ["## v3 rebuild", "", "| field | value |", "|---|---|"]
  out += [f"| {k} | {v} |" for k, v in r["v3"].items()]
  out += ["", "## Rows loaded per source (B3, before any cleaning)", "", "| source | rows |",
          "|---|---|"]
  out += [f"| {k} | {v} |" for k, v in r["loaded"].items()]
  steps = ["schema", "math_level_4_5", "long_prompt", "eval_minhash", "pool_minhash",
           "semantic_eval", "semantic_pool", "quota_trim"]
  srcs = sorted({s for st in r["steps"].values() for s in st})
  out += ["", "## Drops per step and source", "",
          "| source | " + " | ".join(steps) + " |", "|---|" + "---|" * len(steps)]
  for s in srcs:
    out.append(f"| {s} | " + " | ".join(str(r["steps"].get(st, {}).get(s, 0)) for st in steps) + " |")
  out.append("| total | " + " | ".join(str(sum(r["steps"].get(st, {}).values())) for st in steps) + " |")
  out += ["", "## Evaluation side of B5 and B6", "", "| eval set | rows |", "|---|---|"]
  out += [f"| {k} | {v} |" for k, v in r["eval_side"].items()]
  if "semantic" in r:
    sem = r["semantic"]
    out += ["", "## B6 semantic pass", "", "| field | value |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in sem.items() if k != "calibration_bands"]
    out += ["", "Calibration sample (rule verdicts per cosine band):", "",
            "| band | pairs in band | sampled | rule-duplicate share |", "|---|---|---|---|"]
    out += [f"| {b['band']} | {b['pairs_in_band']} | {b['sampled']} | {b['rule_duplicate_share']} |"
            for b in sem["calibration_bands"]]
  for title, k in [("Final rows by split", "by_split"), ("By source", "by_source"),
                   ("By genre", "by_genre"), ("By skill", "by_skill"),
                   ("By expected mode (planning prior, not a label)", "by_expected_mode"),
                   ("By split and expected mode", "by_split_and_expected_mode"),
                   ("Yes/no gold", "yes_no_gold"),
                   ("By source and expected mode", "by_source_and_expected_mode")]:
    out += ["", f"## {title}", "", "| key | rows |", "|---|---|"]
    out += [f"| {a} | {b} |" for a, b in f[k].items()]
  out += ["", f"Total: {f['total']}. With options (jev possible): {f['with_options']}. "
          f"Open-answer share: {f['open_answer_share']}. Longest cot prompt: "
          f"{f['max_prompt_tokens']} tokens. Largest source share of the pool: "
          f"{f['largest_source_share']}.", ""]
  if "files" in r:
    out += ["## Output files", "", "| file | rows | sha256 |", "|---|---|---|"]
    out += [f"| {k} | {v['rows']} | `{v['sha256']}` |" for k, v in r["files"].items()]
  return "\n".join(out) + "\n"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--no-semantic", action="store_true")
  args = ap.parse_args()
  final, frozen, report = run(semantic_pass=not args.no_semantic)
  write(final, frozen, report)
  (DOCS / "v4_build_report.md").write_text(report_markdown(report), encoding="utf-8")
  slim = {k: v for k, v in report.items() if k != "semantic_calibration_sample"}
  (DOCS / "v4_build_report.json").write_text(json.dumps(slim, indent=1), encoding="utf-8")
  (DOCS / "semantic_calibration.json").write_text(json.dumps({
      "threshold": report.get("semantic", {}).get("threshold"),
      "bands": report.get("semantic", {}).get("calibration_bands"),
      "sample": report.get("semantic_calibration_sample", [])}, indent=1), encoding="utf-8")
  print(json.dumps(report["final"], indent=1))
  print(json.dumps(report["steps"], indent=1))


if __name__ == "__main__":
  main()
