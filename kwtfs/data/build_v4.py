"""Build the v4 candidate pool (Phase 1 of docs/v4-plan.md). CPU only, no model.

    python -m kwtfs.data.register --fetch      # once: pinned downloads + hashes
    python -m kwtfs.data.build_v4              # writes data/kwtfs/v4/*

Steps, in order (each one's drops are counted per source in the report):
1. v3: rebuild the v3 items exactly (kwtfs.data.build: seed 0, the audit
   decisions in docs/data/audit_decisions.json, the 512-token prompt drop) and
   the v3 hard OOD. The v3 test/val/ood/ood_hard rows are frozen: they stay out
   of the pool and join the evaluation side of the contamination check. The v3
   sft/rl rows enter the v4 pool unchanged (same ids).
2. load: every accepted train source (kwtfs.data.loaders_v4), a GSM8K top-up of
   train rows v3 did not use, and the v4 generators (kwtfs.data.generators).
3. schema: schema.problems_v4 (v3 checks plus skill / source_split rules).
4. long prompts: drop items whose longest profiling prompt (cot or think) is over
   512 Qwen3 tokens, as v3 did; the token count is stored in meta.prompt_tokens so
   the RL 448-token cut can be applied later without re-tokenising.
5. sample: stratified to per-source quotas (with 10% headroom for later drops).
   Every dedup step compares the question plus its sorted options
   (loaders_v4.dedup_text), since some sources repeat a stem with new options.
6. eval contamination (MinHash): drop pool items whose word-5-gram Jaccard with
   any evaluation item is >= 0.8, whatever the gold. The evaluation side is the
   public test/validation splits of every source, MMLU-Pro, BBH, and the frozen
   v3 test/val/ood/ood_hard.
7. pool near-duplicates (MinHash, v3 rule: Jaccard >= 0.8 and the same gold).
8. paraphrases (embeddings, kwtfs.data.semantic): against the evaluation side
   and inside the pool. Templated sources are exempt (see semantic.py).
9. trim to quota, then plan splits: ood_v4 = whole held-out sources (StrategyQA,
   FOLIO) and a whole held-out skill (constraint solving: gen-logicgrid);
   test_v4 = a stratified slice of every other new source and generator; the
   rest stays "pool" for Phase 3 to label and select from.

All dedup runs before any split is assigned, so no near-copy can straddle splits.
Nothing here runs a model or assigns a mode label: meta.expected_mode is a
planning prior from the source register and the generator knobs, used only to
check the planned mix, never as a label.
"""

from __future__ import annotations

import argparse
import collections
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
MAX_PROMPT_TOKENS = 512  # as v3 (kwtfs.data.build.drop_long)
RL_PROMPT_TOKENS = 448  # the GRPO max_prompt_length; recorded, not enforced here
TOKENIZER = ("Qwen/Qwen3-1.7B", "tokenizer.json")  # the tokenizer v3 used for the drop

# Items kept per new source after cleaning (before splits). None = all usable rows.
QUOTAS = {
    "svamp": None, "mawps": None, "math": 3500, "strategyqa": None, "boolq": 2500,
    "piqa": 1500, "siqa": 1500, "winogrande": 2000, "hellaswag": 1500, "quartz": 1500,
    "logiqa": 2000, "proofwriter": 3000, "folio": None, "gsm8k-topup": 1500,
}
GEN_PER_CELL = 120  # ~5.9k generated items
HELDOUT_SOURCES = ("strategyqa", "folio")
HELDOUT_SKILL_SOURCES = ("gen-logicgrid",)  # constraint-solving appears nowhere else
TEST_V4_PER_SOURCE = 120
TEST_V4_PER_GENERATOR = 100


# -- v3 reconstruction -----------------------------------------------------------

def _tokenizer():
  from huggingface_hub import hf_hub_download  # pylint: disable=g-import-not-at-top
  from tokenizers import Tokenizer  # pylint: disable=g-import-not-at-top
  return Tokenizer.from_file(hf_hub_download(*TOKENIZER, token=register._token()))  # pylint: disable=protected-access


def prompt_tokens(items, tok) -> dict[str, int]:
  from kwtfs.data import profile  # pylint: disable=g-import-not-at-top
  out = {}
  for mode in ("cot", "think"):
    texts = [profile.prompt(it, mode) for it in items]
    for it, enc in zip(items, tok.encode_batch(texts)):
      out[it.id] = max(out.get(it.id, 0), len(enc.ids))
  return out


def v3_items(tok):
  """The v3 items exactly as v3 built them: build(), the long-prompt drop, the audit."""
  items, _ = build.build(seed=SEED)
  n = prompt_tokens(items, tok)
  long_ids = {i for i, k in n.items() if k > MAX_PROMPT_TOKENS}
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
  for it in kept + hard:
    it.meta["v3_split"] = it.split
    it.meta["prompt_tokens"] = n.get(it.id)
    it.source_split = "train" if not it.source.startswith("proc-") else "generated"
    it.skill = it.skill or _v3_skill(it)
  return kept, hard, {"long_prompt_dropped": len(long_ids), "audit_dropped": len(dec["drop"]),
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
    it.skill = "multi-step-arithmetic"
    it.source_split = "train"
    it.lang = "en"
    it.source = "gsm8k"
    it.meta["v4_topup"] = True
    out.append(it)
  return out


# -- expected mode (a planning prior, never a label) -----------------------------

def expected_mode(it) -> str:
  """fast | boundary | cot: where we expect the item to sit, from source and knobs."""
  s, d = it.source, it.difficulty
  if s in ("piqa", "siqa", "hellaswag", "arc", "openbookqa", "commonsenseqa", "bev-decision",
           "boolq", "proc-compare"):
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
  return "boundary"  # svamp, mawps, winogrande, quartz, logiqa, strategyqa


# -- sampling ----------------------------------------------------------------------

def _strata(it) -> tuple:
  d = it.difficulty
  return (it.domain, d.get("level"), d.get("qdep"), d.get("steps"), d.get("span"),
          d.get("length"), d.get("people"), d.get("hops"), d.get("gap"))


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

def run(gen_per_cell: int = GEN_PER_CELL, semantic_pass: bool = True, log=print):
  t0 = time.time()
  report = {"seed": SEED, "steps": {}, "notes": []}
  drops = collections.defaultdict(lambda: collections.Counter())  # step -> source -> n
  examples = collections.defaultdict(list)
  tok = _tokenizer()

  # 1. v3
  v3, v3_hard, v3_info = v3_items(tok)
  frozen = [it for it in v3 if it.split in ("test", "val", "ood")] + v3_hard
  v3_pool = [it for it in v3 if it.split in ("sft", "rl")]
  report["v3"] = {**v3_info, "rebuilt_total": len(v3), "rebuilt_ood_hard": len(v3_hard),
                  "frozen_by_split": dict(collections.Counter(it.split for it in frozen)),
                  "pool_from_v3": len(v3_pool),
                  "v3_reported_total": 12998, "matches_v3_count": len(v3) == 12998}
  log(f"v3 rebuilt: {len(v3)} items (+{len(v3_hard)} hard OOD); frozen {len(frozen)}")

  # 2. load
  loaded: dict[str, list] = loaders_v4.load_train()
  loaded["gsm8k-topup"] = gsm8k_topup({it.id for it in v3})
  gen = generators.all_generators(gen_per_cell)
  report["loaded"] = {k: len(v) for k, v in loaded.items()}
  report["loaded"]["generators"] = dict(collections.Counter(it.source for it in gen))
  log(f"loaded {sum(map(len, loaded.values()))} source rows + {len(gen)} generated")

  # 3. schema
  def check(items, name):
    ok = []
    for it in items:
      p = schema.problems_v4(it)
      if p:
        drops["schema"][name] += 1
        if len(examples["schema"]) < 20:
          examples["schema"].append({"id": it.id, "problems": p})
      else:
        ok.append(it)
    return ok
  loaded = {k: check(v, k) for k, v in loaded.items()}
  gen = check(gen, "generators")
  v3_pool = [it for it in v3_pool if not schema.problems(it)]

  # 4. long prompts (on everything new; v3 rows were already cut by v3's rule)
  for k in list(loaded):
    n = prompt_tokens(loaded[k], tok)
    keep = []
    for it in loaded[k]:
      it.meta["prompt_tokens"] = n[it.id]
      if n[it.id] > MAX_PROMPT_TOKENS:
        drops["long_prompt"][k] += 1
      else:
        keep.append(it)
    loaded[k] = keep
  n = prompt_tokens(gen, tok)
  for it in gen:
    it.meta["prompt_tokens"] = n[it.id]
  gen_long = [it for it in gen if n[it.id] > MAX_PROMPT_TOKENS]
  drops["long_prompt"]["generators"] += len(gen_long)
  gen = [it for it in gen if n[it.id] <= MAX_PROMPT_TOKENS]

  # 5. sample with headroom
  sampled = {}
  for k, items in loaded.items():
    q = QUOTAS.get(k)
    sampled[k] = stratified(items, None if q is None else int(q * 1.1), (SEED, k))
  new = [it for k in sampled for it in sampled[k]] + gen
  pool = v3_pool + new  # priority order: v3 rows are kept over new near-copies
  for it in pool:
    it.meta["expected_mode"] = expected_mode(it)
  report["sampled"] = {k: len(v) for k, v in sampled.items()}
  log(f"pool candidates: {len(pool)} ({len(v3_pool)} from v3)")

  # 6. eval contamination (MinHash, any gold)
  evals = loaders_v4.eval_items()
  for it in frozen:
    evals.append(schema.Item(id=f"EVAL:v3-{it.split}:{it.id}", source=f"eval:v3-{it.split}",
                             licence="", genre=it.genre, domain=it.domain,
                             question=it.question, options=list(it.options), gold=it.gold,
                             answer_type="text", split="test", source_split="test"))
  report["eval_side"] = dict(collections.Counter(e.source for e in evals))
  t = time.time()
  key = loaders_v4.dedup_text
  hits = dedup.contaminated_mixed(pool, evals, key=key)
  log(f"eval contamination: {len(hits)} hits over {len(evals)} eval rows ({time.time() - t:.0f}s)")
  src = {it.id: it.source for it in pool}
  for pid, (eid, jac) in hits.items():
    drops["eval_minhash"][src[pid]] += 1
    if len(examples["eval_minhash"]) < 40:
      examples["eval_minhash"].append({"pool": pid, "eval": eid, "jaccard": jac})
  pool = [it for it in pool if it.id not in hits]

  # 7. pool near-duplicates (v3 rule)
  kept, dropped = dedup.dedup(pool, key=key)
  for pid, kid in dropped.items():
    drops["pool_minhash"][src[pid]] += 1
    if len(examples["pool_minhash"]) < 40:
      examples["pool_minhash"].append({"dropped": pid, "kept": kid})
  pool = kept

  # 8. paraphrases
  if semantic_pass:
    t = time.time()
    emb = semantic.Embedder()
    sem, stats = semantic.paraphrase_drops(pool, evals, emb, text=key)
    report["semantic"] = {**stats, "pool_threshold": semantic.POOL_THRESHOLD,
                          "eval_threshold": semantic.EVAL_THRESHOLD,
                          "eval_any_gold": semantic.EVAL_ANY_GOLD,
                          "exempt": list(semantic.EXEMPT_PREFIXES),
                          "seconds": round(time.time() - t)}
    for pid, (oid, cos, kind) in sem.items():
      drops[f"semantic_{kind}"][src[pid]] += 1
      if len(examples[f"semantic_{kind}"]) < 40:
        examples[f"semantic_{kind}"].append({"dropped": pid, "match": oid, "cosine": round(cos, 3)})
    pool = [it for it in pool if it.id not in sem]
    log(f"semantic: {len(sem)} dropped ({time.time() - t:.0f}s)")
  else:
    report["notes"].append("semantic pass skipped")

  # 9. trim to quota, then splits
  by_src = collections.defaultdict(list)
  for it in pool:
    key = "gsm8k-topup" if it.meta.get("v4_topup") else it.source
    by_src[key].append(it)
  final = []
  for key, items in by_src.items():
    q = QUOTAS.get(key)
    if key in sampled and q is not None and len(items) > q:
      trimmed = stratified(items, q, (SEED, "trim", key))
      drops["quota_trim"][key] += len(items) - len(trimmed)
      items = trimmed
    final += items
  assign_splits(final)

  report["steps"] = {k: dict(v) for k, v in drops.items()}
  report["examples"] = dict(examples)
  report["final"] = summarise(final)
  report["seconds"] = round(time.time() - t0)
  return final, frozen, report


def assign_splits(items):
  """ood_v4 by whole source / skill; test_v4 a stratified slice; the rest 'pool'."""
  by = collections.defaultdict(list)
  for it in items:
    if it.meta.get("v3_split"):
      it.split = "pool"  # v3 sft/rl rows: available to Phase 3 like any other
      continue
    if it.source in HELDOUT_SOURCES:
      it.split, it.meta["ood_v4_kind"] = "ood_v4", "heldout_source"
    elif it.source in HELDOUT_SKILL_SOURCES:
      it.split, it.meta["ood_v4_kind"] = "ood_v4", "heldout_skill"
    else:
      it.split = "pool"
      if not it.meta.get("v4_topup"):
        by[it.source].append(it)
  for srcname, group in sorted(by.items()):
    n = TEST_V4_PER_GENERATOR if srcname.startswith("gen-") else TEST_V4_PER_SOURCE
    for it in stratified(group, min(n, len(group) // 5), (SEED, "test_v4", srcname)):
      it.split = "test_v4"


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
      "answer_type": c(lambda it: it.answer_type),
      "over_rl_448_tokens": sum((it.meta.get("prompt_tokens") or 0) > RL_PROMPT_TOKENS
                                for it in items),
      "by_source_and_expected_mode": c(lambda it: f"{it.source}/{it.meta.get('expected_mode')}"),
  }


def sha256(path: pathlib.Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def write(final, frozen, report):
  OUT.mkdir(parents=True, exist_ok=True)
  files = {
      "pool.jsonl": [it for it in final if it.split == "pool"],
      "test_v4.jsonl": [it for it in final if it.split == "test_v4"],
      "ood_v4.jsonl": [it for it in final if it.split == "ood_v4"],
      "v3_frozen_rebuilt.jsonl": frozen,
  }
  for name, items in files.items():
    schema.write(OUT / name, items)
  manifest = {name: sha256(OUT / name) for name in files}
  (OUT / "MANIFEST.sha256").write_text(
      "".join(f"{h}  {n}\n" for n, h in sorted(manifest.items())))
  report["files"] = {n: {"rows": len(files[n]), "sha256": manifest[n]} for n in files}
  reg_path = register.RAW / "REGISTER.json"
  if reg_path.exists():
    reg = json.loads(reg_path.read_text())
    report["source_hashes"] = {k: register.content_hash(k, reg) for k in reg}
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
  out += ["", "## Rows loaded per source (before any cleaning)", "", "| source | rows |", "|---|---|"]
  for k, v in r["loaded"].items():
    if isinstance(v, dict):
      out += [f"| {g} | {n} |" for g, n in v.items()]
    else:
      out.append(f"| {k} | {v} |")
  steps = ["schema", "long_prompt", "eval_minhash", "pool_minhash", "semantic_eval",
           "semantic_pool", "quota_trim"]
  srcs = sorted({s for st in r["steps"].values() for s in st})
  out += ["", "## Drops per step and source", "",
          "| source | " + " | ".join(steps) + " |", "|---|" + "---|" * len(steps)]
  for s in srcs:
    out.append(f"| {s} | " + " | ".join(str(r["steps"].get(st, {}).get(s, 0)) for st in steps) + " |")
  out.append("| total | " + " | ".join(str(sum(r["steps"].get(st, {}).values())) for st in steps) + " |")
  out += ["", "## Evaluation side of the contamination check", "", "| eval set | rows |", "|---|---|"]
  out += [f"| {k} | {v} |" for k, v in r["eval_side"].items()]
  if "semantic" in r:
    out += ["", "## Semantic pass settings", "", "| field | value |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in r["semantic"].items()]
  for title, key in [("Final rows by split", "by_split"), ("By source", "by_source"),
                     ("By genre", "by_genre"), ("By skill", "by_skill"),
                     ("By expected mode (planning prior, not a label)", "by_expected_mode"),
                     ("By split and expected mode", "by_split_and_expected_mode"),
                     ("By source and expected mode", "by_source_and_expected_mode")]:
    out += ["", f"## {title}", "", "| key | rows |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in f[key].items()]
  out += ["", f"Total: {f['total']}. With options (jev possible): {f['with_options']}. "
          f"Prompts over the 448-token RL budget: {f['over_rl_448_tokens']}.", ""]
  if "files" in r:
    out += ["## Output files", "", "| file | rows | sha256 |", "|---|---|---|"]
    out += [f"| {k} | {v['rows']} | `{v['sha256']}` |" for k, v in r["files"].items()]
  return "\n".join(out) + "\n"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--gen-per-cell", type=int, default=GEN_PER_CELL)
  ap.add_argument("--no-semantic", action="store_true")
  args = ap.parse_args()
  final, frozen, report = run(args.gen_per_cell, not args.no_semantic)
  write(final, frozen, report)
  (DOCS / "v4_build_report.md").write_text(report_markdown(report), encoding="utf-8")
  (DOCS / "v4_build_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
  print(json.dumps(report["final"], indent=1))
  print(json.dumps(report["steps"], indent=1))


if __name__ == "__main__":
  main()
