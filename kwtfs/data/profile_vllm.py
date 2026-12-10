"""v4 self-labelling profiler on vLLM (docs/v4-data-plan.md, section 8).

    python -m kwtfs.data.profile_vllm --model Qwen/Qwen3-1.7B \
        --items data/kwtfs/v4/pilot_500.jsonl --out runs/v4-profile/1.7b [--gcs gs://.../]

Same measurement as the v3 JAX profiler (kwtfs/data/profile.py), on vLLM with
automatic prefix caching:
- prompts: profile.prompt (system "You are a careful assistant.", thinking off,
  the rotating example letter), unchanged;
- jev: one forward step; the softmax over the option-letter tokens only, read
  from the next-token logprobs. Stored: the full letter distribution, p_gold
  (the soft score the plan asks for) and the argmax as jev_correct;
- direct and cot: K = 4 samples at temperature 0.7, top_k 50, top_p 1.0 (as v3).
  The direct cap is the evaluator's DIRECT_STEPS (48), so profile and eval share
  one constant (gap G4); the cot cap is 256;
- adaptive top-up (8.4): after round one, an item gets 8 more samples per sampled
  mode when its two half-labels disagree or its utility margin is below 0.10;
- every completion, its correctness, its token count and wall-clock seconds are
  stored, so any label rule can be recomputed later.

Rows are appended to <out>/profile.jsonl as they finish and the run resumes from
it; with --gcs the file is copied to GCS after every chunk, so a preempted spot
machine loses at most one chunk. Order (8.6): frozen v3 eval sets, then the new
eval sets, then training candidates.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import time

from kwtfs import format as fmt
from kwtfs.data import profile, schema
from kwtfs.eval.evaluate import COT_STEPS, DIRECT_STEPS

LAMBDA = 0.0005  # utility U = p - LAMBDA * tokens (v2/v3); labels for other lambdas later
K_FIRST, K_TOPUP = 4, 8
TOPUP_MARGIN = 0.10
TEMPERATURE, TOP_K = 0.7, 50
SPLIT_ORDER = ("test", "val", "ood", "ood_hard", "test_v4", "val_v4", "ood_v4", "pool")
CAPS = {"direct": DIRECT_STEPS, "cot": COT_STEPS}


# -- pure helpers (unit-tested without a GPU) -----------------------------------------

def letter_distribution(top_logprobs: dict[int, float], letter_ids: list[int], n: int) -> dict:
  """Softmax over the first n option letters, from next-token logprobs.

  A letter missing from the returned top-k gets -inf (probability ~0); if every
  letter is missing the distribution is uniform, and the caller should raise k."""
  scores = [top_logprobs.get(tid, -math.inf) for tid in letter_ids[:n]]
  hi = max(scores)
  if hi == -math.inf:
    return {fmt.LETTERS[i]: 1.0 / n for i in range(n)}
  ex = [math.exp(s - hi) if s != -math.inf else 0.0 for s in scores]
  tot = sum(ex)
  return {fmt.LETTERS[i]: e / tot for i, e in enumerate(ex)}


def jev_row(it: schema.Item, dist: dict, seconds: float) -> dict:
  gold = fmt.LETTERS[[profile._norm(o) for o in it.options].index(profile._norm(it.gold))]  # pylint: disable=protected-access
  best = max(dist, key=dist.get)
  return {"id": it.id, "mode": "jev", "probs": dist, "p_gold": dist[gold],
          "jev_correct": best == gold, "correct": [best == gold], "tokens": [1],
          "answers": [best], "seconds": [seconds]}


def sampled_row(it: schema.Item, mode: str, texts: list[str], tokens: list[int],
                seconds: list[float], round_: int) -> dict:
  answers = [profile.extract(t, mode) for t in texts]
  return {"id": it.id, "mode": mode, "k": len(texts), "round": round_,
          "correct": [profile.grade(it, a) for a in answers], "tokens": tokens,
          "seconds": seconds, "answers": answers, "texts": texts}


def utilities(rows: list[dict]) -> dict[str, float]:
  """U_m = p_m - LAMBDA * mean tokens; jev uses the soft p_gold."""
  out = {}
  for r in rows:
    if r["mode"] == "jev":
      out["jev"] = r["p_gold"] - LAMBDA * 1
    else:
      c = r["correct"]
      out[r["mode"]] = sum(c) / len(c) - LAMBDA * sum(r["tokens"]) / len(r["tokens"])
  return out


def needs_topup(rows: list[dict]) -> bool:
  """8.4: the two half-labels disagree, or the top-two margin is below 0.10."""
  u = utilities(rows)
  if len(u) < 2:
    return False
  ranked = sorted(u.values(), reverse=True)
  if ranked[0] - ranked[1] < TOPUP_MARGIN:
    return True
  halves = []
  for h in (0, 1):
    hu = {}
    for r in rows:
      if r["mode"] == "jev":
        hu["jev"] = u["jev"]
        continue
      k = len(r["correct"])
      idx = range(0, k // 2) if h == 0 else range(k // 2, k)
      c = [r["correct"][i] for i in idx]
      t = [r["tokens"][i] for i in idx]
      hu[r["mode"]] = sum(c) / len(c) - LAMBDA * sum(t) / len(t)
    order = {"jev": 0, "direct": 1, "cot": 2}  # exact ties go to the cheaper mode
    halves.append(max(hu, key=lambda m: (hu[m], -order[m])))
  return halves[0] != halves[1]


def merge(first: dict, extra: dict) -> dict:
  out = dict(first)
  for key in ("correct", "tokens", "seconds", "answers", "texts"):
    out[key] = first[key] + extra[key]
  out["k"] = len(out["correct"])
  out["round"] = 2
  return out


def ordered(items: list[schema.Item]) -> list[schema.Item]:
  rank = {s: i for i, s in enumerate(SPLIT_ORDER)}
  return sorted(items, key=lambda it: (rank.get(it.split, len(rank)), len(it.question)))


# -- the engine -------------------------------------------------------------------------

class VllmProfiler:

  def __init__(self, model: str, dtype: str = "auto", max_model_len: int = 1024,
               gpu_memory_utilization: float = 0.90, seed: int = 0):
    from vllm import LLM  # pylint: disable=g-import-not-at-top
    self.llm = LLM(model=model, dtype=dtype, max_model_len=max_model_len, seed=seed,
                   enable_prefix_caching=True, gpu_memory_utilization=gpu_memory_utilization)
    tok = self.llm.get_tokenizer()
    self.letter_ids = []
    for letter in fmt.LETTERS:
      enc = tok.encode(letter, add_special_tokens=False)
      if len(enc) != 1:
        raise ValueError(f"option letter {letter!r} is not one token: {enc}")
      self.letter_ids.append(enc[0])
    self.seed = seed

  def jev(self, items):
    from vllm import SamplingParams  # pylint: disable=g-import-not-at-top
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
    t0 = time.time()
    outs = self.llm.generate([profile.prompt(it, "jev") for it in items], sp, use_tqdm=False)
    per = (time.time() - t0) / max(1, len(items))
    rows = []
    for it, o in zip(items, outs):
      lp = {tid: v.logprob for tid, v in (o.outputs[0].logprobs[0] or {}).items()}
      rows.append(jev_row(it, letter_distribution(lp, self.letter_ids, len(it.options)), per))
    return rows

  def sampled(self, items, mode, k, round_=1):
    from vllm import SamplingParams  # pylint: disable=g-import-not-at-top
    self.seed += 1
    sp = SamplingParams(n=k, temperature=TEMPERATURE, top_k=TOP_K, top_p=1.0,
                        max_tokens=CAPS[mode], seed=self.seed)
    t0 = time.time()
    outs = self.llm.generate([profile.prompt(it, mode) for it in items], sp, use_tqdm=False)
    total = time.time() - t0
    ntok = sum(len(c.token_ids) for o in outs for c in o.outputs) or 1
    rows = []
    for it, o in zip(items, outs):
      toks = [len(c.token_ids) for c in o.outputs]
      secs = [total * t / ntok for t in toks]  # batch wall-clock shared by generated tokens
      rows.append(sampled_row(it, mode, [c.text for c in o.outputs], toks, secs, round_))
    return rows


def run(prof, items, out: pathlib.Path, chunk: int = 256, gcs: str | None = None, log=print):
  out.mkdir(parents=True, exist_ok=True)
  path = out / "profile.jsonl"
  done = {}
  if path.exists():
    for line in path.read_text(encoding="utf-8").splitlines():
      r = json.loads(line)
      done.setdefault(r["id"], {})[r["mode"]] = r
  def pending(it):
    have = done.get(it.id, {})
    if set(profile.modes_for(it)) - set(have):
      return True
    return needs_topup(list(have.values())) and not any(r.get("topped_up") for r in have.values())
  todo = [it for it in ordered(items) if pending(it)]
  log(f"{len(todo)} of {len(items)} items to profile ({len(done)} with saved rows)")
  t0 = time.time()
  with path.open("a", encoding="utf-8") as fh:
    for s in range(0, len(todo), chunk):
      batch = todo[s:s + chunk]
      rows = {it.id: dict(done.get(it.id, {})) for it in batch}
      opt = [it for it in batch if it.options and "jev" not in rows[it.id]]
      for r in prof.jev(opt) if opt else []:
        rows[r["id"]]["jev"] = r
      for mode in ("direct", "cot"):
        need = [it for it in batch if mode not in rows[it.id]]
        for r in prof.sampled(need, mode, K_FIRST) if need else []:
          rows[r["id"]][mode] = r
      top = [it for it in batch if needs_topup(list(rows[it.id].values()))
             and not any(r.get("topped_up") for r in rows[it.id].values())]
      for mode in ("direct", "cot"):
        for r in prof.sampled(top, mode, K_TOPUP, round_=2) if top else []:
          rows[r["id"]][mode] = {**merge(rows[r["id"]][mode], r), "topped_up": True}
      for it in batch:
        for m, r in rows[it.id].items():
          if done.get(it.id, {}).get(m) is not r:
            fh.write(json.dumps({**r, "split": it.split, "source": it.source},
                                ensure_ascii=False) + "\n")
        done[it.id] = rows[it.id]
      fh.flush()
      if gcs:
        subprocess.run(["gcloud", "storage", "cp", str(path), gcs.rstrip("/") + "/profile.jsonl"],
                       check=False, capture_output=True)
      rate = (s + len(batch)) / max(1e-9, time.time() - t0)
      log(f"{s + len(batch)}/{len(todo)} items, {rate:.2f} items/s, topped up {len(top)}")
  return path


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", required=True, help="e.g. Qwen/Qwen3-1.7B")
  ap.add_argument("--items", required=True, nargs="+", help="item files (jsonl)")
  ap.add_argument("--out", required=True)
  ap.add_argument("--chunk", type=int, default=256)
  ap.add_argument("--limit", type=int, default=0)
  ap.add_argument("--dtype", default="auto", help="float16 on T4 (no bf16)")
  ap.add_argument("--gcs", default=None, help="gs:// prefix mirrored after every chunk")
  args = ap.parse_args()
  items = [it for f in args.items for it in schema.read(f)]
  if args.limit:
    items = ordered(items)[:args.limit]
  prof = VllmProfiler(args.model, dtype=args.dtype)
  run(prof, items, pathlib.Path(args.out), args.chunk, args.gcs)


if __name__ == "__main__":
  main()
