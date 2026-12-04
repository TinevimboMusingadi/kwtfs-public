"""B7 answer-key audit with Gemini as an independent checker (docs/v4-data-plan.md, section 7).

    python -m kwtfs.data.audit_v4 --pilot 500          # the pilot: tokens, cost, flag rates
    python -m kwtfs.data.audit_v4 --all --max-usd 30    # the full run, only after approval

Gemini checks answer keys. It never sets a mode label.

Protocol per item (non-procedural items only; generator gold is right by construction):
1. solve: Gemini answers the item (temperature 0) and gives a confidence;
2. if that answer disagrees with the gold, a second call with different wording re-solves it;
3. if both calls disagree with the gold and agree with each other, the item is queued
   for triage (fix, drop, or keep with a reason). bev items whose labels record real
   outcomes are flagged but stand, as in v3.

Every response is cached in data/kwtfs/v4/audit/cache.jsonl, keyed by (model, prompt
version, call, item hash), so nothing is paid for twice. The API key is read from
GEMINI_API_KEY and never printed.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import http.client
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request

from kwtfs.data import schema, sources

OUT = sources.ROOT / "data" / "kwtfs" / "v4"
AUDIT = OUT / "audit"
MODEL = "gemini-4-hydrogen"  # user's choice (2026-12-04); the pilot used gemini-3.8-flash
# USD per 1M tokens, thinking counted as output. These are deliberately HIGH assumed
# prices (the pricing page was not reachable from the build machine): budgets computed
# with them are upper bounds. Replace with the real prices for an exact estimate.
PRICE_PER_M = {"input": 1.00, "output": 8.00}
THINKING_BUDGET = 1024
PROMPT_VERSION = "v1"
SPLIT_FILES = ("pool", "test_v4", "val_v4", "ood_v4")
LETTERS = "ABCDEF"

_SOLVE = ("Solve the question below. Think it through, then reply with JSON only: "
          '{{"answer": <{fmt}>, "confidence": <a number from 0 to 1>}}.\n\n{q}')
_RECHECK = ("An answer key may contain a mistake. Work out the correct answer to this "
            "question independently and carefully. Reply with JSON only: "
            '{{"answer": <{fmt}>, "confidence": <a number from 0 to 1>}}.\n\n{q}')


def render(it: schema.Item) -> tuple[str, str]:
  """The question text and the answer format Gemini must use."""
  if it.options:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(it.options))
    return f"{it.question}\n\nOptions:\n{opts}", "the letter of the correct option, as a string"
  return it.question, "the final numeric answer, as a number"


def parse(text: str) -> dict | None:
  m = re.search(r"\{.*\}", text or "", re.S)
  if not m:
    return None
  try:
    d = json.loads(m.group(0))
  except json.JSONDecodeError:
    return None
  return d if "answer" in d else None


def correct(it: schema.Item, answer) -> bool | None:
  """True/False against the gold, None when the answer cannot be read."""
  if answer is None:
    return None
  a = str(answer).strip()
  if it.options:
    m = re.match(r"^\(?([A-F])\)?\.?$", a.upper())
    if m:
      idx = LETTERS.index(m.group(1))
      return idx < len(it.options) and it.options[idx].strip().lower() == it.gold.strip().lower()
    return a.lower() == it.gold.strip().lower()
  try:
    return abs(float(a.replace(",", "")) - float(it.gold.replace(",", ""))) < 1e-4 * max(
        1.0, abs(float(it.gold)))
  except ValueError:
    return None


def same_answer(it: schema.Item, a, b) -> bool:
  if a is None or b is None:
    return False
  if it.options:
    return str(a).strip().upper()[:1] == str(b).strip().upper()[:1]
  try:
    return abs(float(str(a).replace(",", "")) - float(str(b).replace(",", ""))) < 1e-6
  except ValueError:
    return str(a).strip() == str(b).strip()


class Gemini:
  """Minimal REST client with retries, a response cache and token accounting."""

  def __init__(self, model=None, cache_path=AUDIT / "cache.jsonl", max_usd: float | None = None):
    model = model or MODEL
    self.model, self.cache_path, self.max_usd = model, cache_path, max_usd
    self.key = os.environ["GEMINI_API_KEY"]
    self.lock = threading.Lock()
    self.tokens = collections.Counter()
    self.cache = {}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
      for line in cache_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        self.cache[r["key"]] = r

  def usd(self) -> float:
    return (self.tokens["input"] * PRICE_PER_M["input"]
            + self.tokens["output"] * PRICE_PER_M["output"]) / 1e6

  def call(self, key: str, prompt: str) -> dict:
    if key in self.cache:
      return self.cache[key]
    if self.max_usd is not None and self.usd() >= self.max_usd:
      raise RuntimeError(f"budget of ${self.max_usd} reached")
    body = json.dumps({
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "seed": 0,
                             "thinkingConfig": {"thinkingBudget": THINKING_BUDGET},
                             "responseMimeType": "application/json"},
    }).encode()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
    for attempt in range(6):
      req = urllib.request.Request(url, data=body, headers={
          "x-goog-api-key": self.key, "Content-Type": "application/json"})
      try:
        with urllib.request.urlopen(req, timeout=120) as resp:
          d = json.load(resp)
        break
      except urllib.error.HTTPError as e:
        if e.code in (429, 500, 502, 503, 504) and attempt < 5:
          time.sleep(2 ** attempt + random.random())
          continue
        raise RuntimeError(f"Gemini HTTP {e.code}") from None
      except (urllib.error.URLError, OSError, http.client.HTTPException):  # resets, timeouts
        if attempt < 5:
          time.sleep(2 ** attempt)
          continue
        raise
    u = d.get("usageMetadata", {})
    text = "".join(p.get("text", "") for c in d.get("candidates", [])[:1]
                   for p in c.get("content", {}).get("parts", []))
    rec = {"key": key, "text": text, "input": u.get("promptTokenCount", 0),
           "output": u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)}
    with self.lock:
      self.tokens["input"] += rec["input"]
      self.tokens["output"] += rec["output"]
      self.tokens["calls"] += 1
      self.cache[key] = rec
      with open(self.cache_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


_ADJUDICATE = (
    "You are reviewing an answer key. Question:\n\n{q}\n\n"
    "The answer key says: {gold}\nAn independent solver answered: {solver}\n\n"
    "Decide carefully which is right. Reply with JSON only: "
    '{{"verdict": "KEY" | "SOLVER" | "BOTH" | "NEITHER", "reason": "<one sentence>"}}. '
    "KEY: the key is correct and the solver is wrong. SOLVER: the solver is correct and "
    "the key is wrong. BOTH: the question is ambiguous and more than one answer is "
    "defensible. NEITHER: no answer offered is correct, or the question is broken.")


def _show(it: schema.Item, answer) -> str:
  if it.options:
    m = re.match(r"^\(?([A-F])\)?\.?$", str(answer).strip().upper())
    if m and LETTERS.index(m.group(1)) < len(it.options):
      return f"{m.group(1)}. {it.options[LETTERS.index(m.group(1))]}"
    return str(answer)
  return str(answer)


def adjudicate(g: Gemini, it: schema.Item, flag: dict) -> dict:
  """Third call for a queued item: is the key or the solver right?"""
  q, _ = render(it)
  gold = it.gold
  if it.options:
    gold = f"{LETTERS[[o.strip().lower() for o in it.options].index(it.gold.strip().lower())]}. {it.gold}"
  key = f"{g.model}|{PROMPT_VERSION}|{it.provenance_hash}|adjudicate"
  r = g.call(key, _ADJUDICATE.format(q=q, gold=gold, solver=_show(it, flag["solve"])))
  d = parse_verdict(r["text"])
  return {**flag, "verdict": d.get("verdict"), "verdict_reason": d.get("reason")}


def parse_verdict(text: str) -> dict:
  m = re.search(r"\{.*\}", text or "", re.S)
  try:
    d = json.loads(m.group(0)) if m else {}
  except json.JSONDecodeError:
    d = {}
  v = str(d.get("verdict", "")).upper()
  return {"verdict": v if v in ("KEY", "SOLVER", "BOTH", "NEITHER") else None,
          "reason": d.get("reason")}


def decision(it: schema.Item, flag: dict) -> tuple[str, str | None]:
  """Map an adjudicated flag to (action, new_gold). bev outcome labels stand."""
  if it.source == "bev-decision":
    return "keep", None
  v = flag.get("verdict")
  if v == "KEY" or v is None:
    return "keep", None
  if v == "SOLVER":
    if it.options:
      m = re.match(r"^\(?([A-F])\)?\.?$", str(flag["solve"]).strip().upper())
      if m and LETTERS.index(m.group(1)) < len(it.options):
        return "fix", it.options[LETTERS.index(m.group(1))]
      return "drop", None
    try:
      return "fix", _fmt_num(float(str(flag["solve"]).replace(",", "")))
    except ValueError:
      return "drop", None
  return "drop", None  # BOTH or NEITHER


def _fmt_num(x: float) -> str:
  return str(int(x)) if float(x).is_integer() else f"{x:.6f}".rstrip("0").rstrip(".")


def audit_item(g: Gemini, it: schema.Item) -> dict:
  q, fmt = render(it)
  base = f"{g.model}|{PROMPT_VERSION}|{it.provenance_hash}"
  r1 = g.call(base + "|solve", _SOLVE.format(fmt=fmt, q=q))
  p1 = parse(r1["text"]) or {}
  ok1 = correct(it, p1.get("answer"))
  out = {"id": it.id, "source": it.source, "split": it.split, "gold": it.gold,
         "solve": p1.get("answer"), "solve_conf": p1.get("confidence"), "solve_ok": ok1}
  if ok1 is False or ok1 is None:
    r2 = g.call(base + "|recheck", _RECHECK.format(fmt=fmt, q=q))
    p2 = parse(r2["text"]) or {}
    ok2 = correct(it, p2.get("answer"))
    out.update(recheck=p2.get("answer"), recheck_conf=p2.get("confidence"), recheck_ok=ok2)
    out["queued"] = ok1 is False and ok2 is False and same_answer(it, p1.get("answer"),
                                                                  p2.get("answer"))
  else:
    out["queued"] = False
  out["outcome_label"] = it.source == "bev-decision"  # flags here stand, as in v3
  return out


def auditable(items):
  return [it for it in items if not it.source.startswith(("gen-", "proc-"))]


def load_items():
  out = []
  for name in SPLIT_FILES:
    out += schema.read(OUT / f"{name}.jsonl")
  return out


def pilot_sample(items, n: int, extra_ids=(), seed: int = 0):
  """n items spread evenly over sources, plus any ids asked for (e.g. known conflicts)."""
  by = collections.defaultdict(list)
  for it in auditable(items):
    by[it.source].append(it)
  rng = random.Random(seed)
  per = max(1, n // len(by))
  picked = []
  for src in sorted(by):
    group = by[src]
    picked += rng.sample(group, min(per, len(group)))
  have = {it.id for it in picked}
  picked += [it for it in items if it.id in set(extra_ids) and it.id not in have]
  return picked


def summarise(results, g: Gemini, n_total: int) -> dict:
  by = collections.defaultdict(lambda: collections.Counter())
  for r in results:
    c = by[r["source"]]
    c["audited"] += 1
    c["solve_disagree"] += r["solve_ok"] is False
    c["unreadable"] += r["solve_ok"] is None
    c["queued"] += bool(r["queued"])
  calls = max(1, len(results))
  per_item = {"input": g.tokens["input"] / calls, "output": g.tokens["output"] / calls}
  usd_per_item = g.usd() / calls
  return {
      "model": g.model, "prompt_version": PROMPT_VERSION, "thinking_budget": THINKING_BUDGET,
      "price_per_million_usd": PRICE_PER_M, "prices_are": "assumed upper bounds, not quoted",
      "audited": len(results), "api_calls": g.tokens["calls"],
      "tokens": dict(g.tokens), "usd_spent_this_run": round(g.usd(), 4),
      "tokens_per_item": {k: round(v, 1) for k, v in per_item.items()},
      "usd_per_item": round(usd_per_item, 6),
      "auditable_items_total": n_total,
      "full_run_estimate_usd": round(usd_per_item * n_total, 2),
      "queued_total": sum(bool(r["queued"]) for r in results),
      "by_source": {k: dict(v) for k, v in sorted(by.items())},
  }


def run(selected, max_usd: float | None, workers: int = 8, tag: str = "pilot", model=None):
  g = Gemini(model=model, max_usd=max_usd)
  results = []
  with cf.ThreadPoolExecutor(workers) as ex:
    futs = {ex.submit(audit_item, g, it): it for it in selected}
    for f in cf.as_completed(futs):
      try:
        results.append(f.result())
      except RuntimeError as e:
        if "budget" in str(e):
          print(f"stopped: {e}")
          break
        print(f"item {futs[f].id} failed: {e}")
      except (OSError, http.client.HTTPException) as e:  # one item failing never kills the run
        print(f"item {futs[f].id} failed: {type(e).__name__}")
  results.sort(key=lambda r: r["id"])
  AUDIT.mkdir(parents=True, exist_ok=True)
  with open(AUDIT / f"gemini_flags_{tag}.jsonl", "w", encoding="utf-8") as fh:
    for r in results:
      fh.write(json.dumps(r, ensure_ascii=False) + "\n")
  return results, g


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--pilot", type=int, default=0)
  ap.add_argument("--all", action="store_true")
  ap.add_argument("--max-usd", type=float, default=2.0)
  ap.add_argument("--extra-ids", default="", help="JSON file with a list of id lists to include")
  ap.add_argument("--workers", type=int, default=8)
  ap.add_argument("--model", default=MODEL)
  ap.add_argument("--tag", default="")
  ap.add_argument("--adjudicate", default="", help="flags file: run the third call on queued items")
  args = ap.parse_args()
  items = load_items()
  pool = auditable(items)
  if args.adjudicate:
    by_id = {it.id: it for it in items}
    flags = [json.loads(l) for l in open(args.adjudicate, encoding="utf-8")]
    todo = [f for f in flags if f["queued"] and by_id[f["id"]].source != "bev-decision"]
    g = Gemini(model=args.model, max_usd=args.max_usd)
    out = []
    with cf.ThreadPoolExecutor(args.workers) as ex:
      futs = {ex.submit(adjudicate, g, by_id[f["id"]], f): f for f in todo}
      for fut in cf.as_completed(futs):
        try:
          out.append(fut.result())
        except (RuntimeError, OSError, http.client.HTTPException) as e:
          print(f"item {futs[fut]['id']} failed: {type(e).__name__}")
    out.sort(key=lambda r: r["id"])
    with open(AUDIT / "adjudicated.jsonl", "w", encoding="utf-8") as fh:
      for r in out:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(collections.Counter(r["verdict"] for r in out)))
    return
  extra = []
  if args.extra_ids:
    extra = [i for group in json.load(open(args.extra_ids)) for i in group]
  if args.all:
    selected, tag = pool, "all"
  else:
    selected, tag = pilot_sample(items, args.pilot or 500, extra), "pilot"
  tag = args.tag or tag
  results, g = run(selected, args.max_usd, workers=args.workers, tag=tag, model=args.model)
  summary = summarise(results, g, len(pool))
  (AUDIT / f"summary_{tag}.json").write_text(json.dumps(summary, indent=1))
  print(json.dumps({k: v for k, v in summary.items() if k != "by_source"}, indent=1))


if __name__ == "__main__":
  main()
