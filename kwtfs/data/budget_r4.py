"""R4 stage 1: do thinking budgets carry signal? (docs/v4-budget-feasibility.md)

Measures each Qwen3 size at several reasoning budgets, in two styles, on a small
stratified sample of the v4 training pool plus all of val_v4:
- cot (today's prompt: no-think chat template, reasoning in the answer) at 32, 64,
  128 and 256 tokens;
- think (Qwen3's native thinking, profile.prompt(..., "think")) at 128, 256 and 512
  thinking tokens.

One sample is generated per draw at the largest budget (K = 4, temperature 0.7,
top_k 50, as kwtfs.data.profile_vllm). A smaller budget b is that same sample cut
at b tokens: sampling is autoregressive, so the first b tokens of a 256-token draw
are a draw from a b-token cap. A sample that ended on its own within b keeps its
own answer and length. Otherwise it is cut at b and forced to answer in the same
way at every budget: the token ids are kept, a fixed suffix is appended (cot:
"\\n<answer>"; think: a closing line, "</think>" and "<answer>"), and a short answer
is generated greedily (at most 12 tokens, stopping at "</answer>"). Its tokens are
the b reasoning tokens plus the forced answer tokens. A think sample whose thinking
closed before b is forced the same way right after its "</think>".

jev and direct are not recomputed: the analysis reads them from the full-v4 profiles.

    # 1. CPU: the item sample (1,500 train-pool items stratified by source + val_v4)
    python -m kwtfs.data.budget_r4 sample --write runs/r4/items.jsonl
    # 2. GPU (scripts/gpu_r4_vm.sh): hidden states, then the budget profile
    python -m kwtfs.data.budget_r4 hidden --model Qwen/Qwen3-4B --items items.jsonl --out runs/4B
    python -m kwtfs.data.budget_r4 gen --model Qwen/Qwen3-4B --items items.jsonl --out runs/4B
    # 3. CPU: the report
    python -m kwtfs.data.budget_r4 analyze --runs runs/r4 --out docs/data/r4_budget.json
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import subprocess
import time

import numpy as np

from kwtfs import format as fmt
from kwtfs.data import profile, schema

LAMBDA = 0.0005
K = 4
TEMPERATURE, TOP_K = 0.7, 50
COT_BUDGETS = (32, 64, 128, 256)
THINK_BUDGETS = (128, 256, 512)
FORCE_TOKENS = 12
COT_SUFFIX = "\n<answer>"
THINK_CUT = "\n\nI have to give the final answer now.\n</think>\n\n<answer>"
THINK_CLOSED = "\n\n<answer>"
THINK_END = "</think>"
SIZES = ("1.7B", "4B", "8B")
N_TRAIN = 1500
ARMS_COT = tuple(f"cot{b}" for b in COT_BUDGETS)
ARMS_THINK = tuple(f"think{b}" for b in THINK_BUDGETS)


# -- the sample -------------------------------------------------------------------------

def stratified(items: list[schema.Item], n: int) -> list[schema.Item]:
  """n items, each source getting its pool share (largest remainder), chosen by a
  hash of the id so the sample is reproducible and independent of file order."""
  by = collections.defaultdict(list)
  for it in items:
    by[it.source].append(it)
  total = len(items)
  quota = {s: n * len(v) / total for s, v in by.items()}
  take = {s: int(q) for s, q in quota.items()}
  for s in sorted(quota, key=lambda s: quota[s] - take[s], reverse=True)[:n - sum(take.values())]:
    take[s] += 1
  out = []
  for s, v in sorted(by.items()):
    v = sorted(v, key=lambda it: hashlib.sha1(f"r4:{it.id}".encode()).hexdigest())
    out += v[:take[s]]
  return out


# -- pure helpers for the cut-and-force rule (tested without a GPU) ---------------------

def cot_plan(ids: list[int], finished: bool, text_upto, budget: int):
  """What to do with one cot sample at one budget.

  Returns ("natural", None) when the sample ended on its own within the budget,
  ("tagged", None) when the cut text already holds a complete answer tag, and
  ("force", ids[:budget]) otherwise."""
  if finished and len(ids) <= budget:
    return "natural", None
  if profile._ANSWER.search(text_upto(budget)):  # pylint: disable=protected-access
    return "tagged", None
  return "force", ids[:budget]


def think_plan(ids: list[int], end_id: int, budget: int):
  """(thinking ids to keep, closed?) for a native-thinking sample at a budget."""
  if end_id in ids[:budget]:
    e = ids.index(end_id)
    return ids[:e + 1], True
  return ids[:budget], False


def forced_answer(text: str) -> str:
  return text.split("</answer>")[0].strip()


# -- GPU: hidden states ------------------------------------------------------------------

def feature_prompt(it: schema.Item) -> str:
  """As kwtfs.mode_value.extract: the auto prompt, the last token is where the mode is chosen."""
  return fmt.chat_prompt(fmt.render_question(it.question, it.options))


def hidden_vllm(model: str, prompts: list[str], dtype: str):
  """Last-token final hidden state from vLLM's pooling runner, if this vLLM offers it."""
  from vllm import LLM  # pylint: disable=g-import-not-at-top
  from vllm.config import PoolerConfig  # pylint: disable=g-import-not-at-top
  errors = []
  for kw in ({"runner": "pooling", "convert": "embed",
              "pooler_config": PoolerConfig(pooling_type="LAST", normalize=False)},
             {"runner": "pooling", "convert": "embed",
              "override_pooler_config": PoolerConfig(pooling_type="LAST", normalize=False)},
             {"task": "embed",
              "override_pooler_config": PoolerConfig(pooling_type="LAST", normalize=False)}):
    try:
      llm = LLM(model=model, dtype=dtype, max_model_len=1024, enable_prefix_caching=False,
                gpu_memory_utilization=0.85, **kw)
      outs = llm.embed(prompts, use_tqdm=False)
      return np.stack([np.asarray(o.outputs.embedding, np.float32) for o in outs]), str(sorted(kw))
    except Exception as e:  # pylint: disable=broad-except
      errors.append(f"{sorted(kw)}: {type(e).__name__}: {str(e)[:300]}")
  raise RuntimeError(" | ".join(errors))


def hidden_hf(model: str, prompts: list[str], batch: int = 8):
  """The same feature with transformers (final norm applied, as Tunix's skip_lm_head)."""
  import torch  # pylint: disable=g-import-not-at-top
  from transformers import AutoModelForCausalLM, AutoTokenizer  # pylint: disable=g-import-not-at-top
  tok = AutoTokenizer.from_pretrained(model)
  tok.padding_side = "left"
  m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16).cuda().eval()
  out = []
  with torch.no_grad():
    for s in range(0, len(prompts), batch):
      enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True,
                add_special_tokens=False).to("cuda")
      # left padding: positions from the mask, so every prompt sees RoPE positions 0..n-1
      pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
      h = m.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                  position_ids=pos).last_hidden_state[:, -1, :]
      out.append(h.float().cpu().numpy())
  del m
  torch.cuda.empty_cache()
  return np.concatenate(out)


def run_hidden(args) -> None:
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  path = out / "hidden.npz"
  if path.exists():
    print(f"[r4] {path} exists", flush=True)
    return
  items = schema.read(args.items)
  prompts = [feature_prompt(it) for it in items]
  # one backend per process, so a failed vLLM engine cannot hold GPU memory for the
  # transformers fallback (the VM script runs `--backend vllm || --backend hf`)
  t0 = time.time()
  if args.backend == "vllm":
    try:
      H, how = hidden_vllm(args.model, prompts, args.dtype)
    except Exception as e:  # pylint: disable=broad-except
      (out / "hidden_vllm_error.txt").write_text(str(e)[:4000])
      raise SystemExit(f"[r4] vLLM pooling failed: {str(e)[:2000]}")
    info = {"backend": "vllm", "config": how}
  else:
    H = hidden_hf(args.model, prompts)
    info = {"backend": "transformers"}
    err = out / "hidden_vllm_error.txt"
    if err.exists():
      info["vllm_error"] = err.read_text()[:2000]
  info["seconds"] = round(time.time() - t0, 1)
  info["norm_mean"] = float(np.linalg.norm(H, axis=1).mean())
  np.savez_compressed(path, H=H.astype(np.float16), ids=np.array([it.id for it in items]))
  (out / "hidden_info.json").write_text(json.dumps(info, indent=1))
  print(f"[r4] hidden {H.shape} via {info}", flush=True)


def check_hidden(args) -> None:
  """Compare the saved features with transformers on the first n items (cosine)."""
  out = pathlib.Path(args.out)
  info = json.loads((out / "hidden_info.json").read_text())
  if info.get("backend") != "vllm" or "check_cosine_min" in info:
    return
  z = np.load(out / "hidden.npz")
  items = schema.read(args.items)[:args.n]
  ref = hidden_hf(args.model, [feature_prompt(it) for it in items], batch=1)
  got = z["H"][:len(items)].astype(np.float32)
  cos = (ref * got).sum(1) / np.linalg.norm(ref, axis=1) / np.linalg.norm(got, axis=1)
  info.update({"check_n": len(items), "check_cosine_min": float(cos.min()),
               "check_norm_ratio": float(np.linalg.norm(got, axis=1).mean()
                                         / np.linalg.norm(ref, axis=1).mean())})
  (out / "hidden_info.json").write_text(json.dumps(info, indent=1))
  print(f"[r4] hidden check {info}", flush=True)


# -- GPU: the budget profile -------------------------------------------------------------

class Engine:

  def __init__(self, model: str, dtype: str, seed: int = 0):
    from vllm import LLM  # pylint: disable=g-import-not-at-top
    self.llm = LLM(model=model, dtype=dtype, max_model_len=2048, seed=seed,
                   enable_prefix_caching=True, gpu_memory_utilization=0.90)
    self.tok = self.llm.get_tokenizer()
    enc = self.tok.encode(THINK_END, add_special_tokens=False)
    assert len(enc) == 1, enc
    self.think_end = enc[0]
    self.seed = seed

  def sample(self, prompts, max_tokens):
    from vllm import SamplingParams  # pylint: disable=g-import-not-at-top
    self.seed += 1
    sp = SamplingParams(n=K, temperature=TEMPERATURE, top_k=TOP_K, top_p=1.0,
                        max_tokens=max_tokens, seed=self.seed)
    return self.llm.generate(prompts, sp, use_tqdm=False)

  def force(self, token_lists):
    from vllm import SamplingParams  # pylint: disable=g-import-not-at-top
    from vllm.inputs import TokensPrompt  # pylint: disable=g-import-not-at-top
    if not token_lists:
      return []
    sp = SamplingParams(temperature=0.0, max_tokens=FORCE_TOKENS, stop=["</answer>"])
    outs = self.llm.generate([TokensPrompt(prompt_token_ids=t) for t in token_lists], sp,
                             use_tqdm=False)
    return [(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in outs]

  def enc(self, s: str) -> list[int]:
    return self.tok.encode(s, add_special_tokens=False)


def _apply(rows, jobs, res) -> None:
  for (it, style, j, b, _, base), (text, n) in zip(jobs, res):
    ans = forced_answer(text)
    rows[it.id][style][j]["b"][b] = {"how": "forced", "answer": ans,
                                     "correct": profile.grade(it, ans), "tokens": base + n}


def budget_rows(eng: Engine, items: list[schema.Item]):
  """One row per item: per sample and budget, the answer, correctness and tokens."""
  cot_suffix = eng.enc(COT_SUFFIX)
  cut_suffix, closed_suffix = eng.enc(THINK_CUT), eng.enc(THINK_CLOSED)
  rows = {it.id: {"id": it.id, "split": it.split, "source": it.source, "cot": [], "think": []}
          for it in items}
  jobs = []  # (item, style, sample index, budget, token ids, base tokens)
  t0 = time.time()
  outs = eng.sample([profile.prompt(it, "cot") for it in items], max(COT_BUDGETS))
  t_cot = time.time() - t0
  for it, o in zip(items, outs):
    for j, c in enumerate(o.outputs):
      ids = list(c.token_ids)
      finished = c.finish_reason == "stop"
      rec = {"n": len(ids), "finished": finished, "text": c.text, "b": {}}
      for b in COT_BUDGETS:
        how, keep = cot_plan(ids, finished, lambda k, ids=ids: eng.tok.decode(ids[:k]), b)
        if how == "natural":
          ans = profile.extract(c.text, "cot")
          rec["b"][b] = {"how": how, "answer": ans, "correct": profile.grade(it, ans),
                         "tokens": len(ids)}
        elif how == "tagged":
          ans = profile.extract(eng.tok.decode(ids[:b]), "cot")
          rec["b"][b] = {"how": how, "answer": ans, "correct": profile.grade(it, ans), "tokens": b}
        else:
          jobs.append((it, "cot", j, b, list(o.prompt_token_ids) + keep + cot_suffix, b))
      rows[it.id]["cot"].append(rec)
  # force each style right after sampling it, while its KV blocks can still be prefix hits
  t0 = time.time()
  _apply(rows, jobs, eng.force([j[4] for j in jobs]))
  t_force, n_force, jobs = time.time() - t0, len(jobs), []
  t0 = time.time()
  outs = eng.sample([profile.prompt(it, "think") for it in items], max(THINK_BUDGETS))
  t_think = time.time() - t0
  for it, o in zip(items, outs):
    for j, c in enumerate(o.outputs):
      ids = list(c.token_ids)
      end = ids.index(eng.think_end) + 1 if eng.think_end in ids else None
      rows[it.id]["think"].append({"n": len(ids), "think_len": end, "text": c.text, "b": {}})
      for b in THINK_BUDGETS:
        keep, closed = think_plan(ids, eng.think_end, b)
        suffix = closed_suffix if closed else cut_suffix
        jobs.append((it, "think", j, b, list(o.prompt_token_ids) + keep + suffix, len(keep)))
  t0 = time.time()
  _apply(rows, jobs, eng.force([j[4] for j in jobs]))
  t_force += time.time() - t0
  n_force += len(jobs)
  for r in rows.values():
    for style in ("cot", "think"):
      for rec in r[style]:
        rec["b"] = {str(k): v for k, v in rec["b"].items()}
  timing = {"cot_s": t_cot, "think_s": t_think, "force_s": t_force, "n_force": n_force}
  return [r for r in rows.values()], timing


def run_gen(args) -> None:
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  path = out / "budget.jsonl"
  done = set()
  if path.exists():
    done = {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines()}
  items = [it for it in schema.read(args.items) if it.id not in done]
  if args.limit:
    items = items[:args.limit]
  print(f"[r4] {len(items)} items to profile ({len(done)} done)", flush=True)
  eng = Engine(args.model, args.dtype)
  t0 = last = time.time()
  with path.open("a", encoding="utf-8") as fh:
    for s in range(0, len(items), args.chunk):
      rows, timing = budget_rows(eng, items[s:s + args.chunk])
      for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
      fh.flush()
      if args.gcs and (time.time() - last > 120 or s + args.chunk >= len(items)):
        subprocess.run(["gcloud", "storage", "cp", str(path), args.gcs.rstrip("/") + "/budget.jsonl"],
                       check=False, capture_output=True)
        last = time.time()
      n = s + len(rows)
      print(f"[r4] {n}/{len(items)} items, {n / (time.time() - t0):.2f} items/s, "
            + json.dumps({k: round(v, 1) for k, v in timing.items()}), flush=True)


# -- CPU: analysis ----------------------------------------------------------------------

def arm_samples(row: dict, prof: dict) -> dict[str, tuple[list[float], list[float]]]:
  """arm -> (correct per sample, tokens per sample). jev is its soft p_gold."""
  out = {}
  if "jev" in prof:
    out["jev"] = ([prof["jev"]["p_gold"]], [1.0])
  if "direct" in prof:
    out["direct"] = ([float(c) for c in prof["direct"]["correct"]],
                     [float(t) for t in prof["direct"]["tokens"]])
  if "cot" in prof:  # today's cot label: unforced, all samples (top-ups included)
    out["cot_profile"] = ([float(c) for c in prof["cot"]["correct"]],
                          [float(t) for t in prof["cot"]["tokens"]])
  for style, budgets in (("cot", COT_BUDGETS), ("think", THINK_BUDGETS)):
    for b in budgets:
      recs = [s["b"][str(b)] for s in row[style]]
      out[f"{style}{b}"] = ([float(r["correct"]) for r in recs], [float(r["tokens"]) for r in recs])
  return out


def u_of(c, t, lam=LAMBDA) -> float:
  return float(np.mean(c) - lam * np.mean(t))


def half(c, t, h):
  """Even (h=0) or odd (h=1) samples; a one-sample arm (jev) is the same in both halves."""
  if len(c) == 1:
    return c, t
  return c[h::2], t[h::2]


ORDER = {"jev": 0, "direct": 1}  # ties go to the cheaper arm


def cost_key(arm: str) -> float:
  if arm in ORDER:
    return ORDER[arm]
  digits = "".join(ch for ch in arm if ch.isdigit())
  return 2 + int(digits or 999) / 1000 + (0.5 if arm.startswith("think") else 0)


def best_arm(u: dict[str, float], arms) -> str:
  return max((a for a in arms if a in u), key=lambda a: (round(u[a], 9), -cost_key(a)))


FALLBACK = {"jev": "direct"}  # a fixed jev policy answers option-free items directly


def arm_for(s: dict, a: str) -> str:
  return a if a in s else FALLBACK.get(a, a)


def oracle_stats(samples: dict[str, dict], arms) -> dict:
  """Mean utility of: each fixed arm, the in-sample oracle, and the split-half oracle
  (pick the arm on even samples, score it on odd ones and vice versa), which removes
  most of the max-of-noisy-estimates bias of the in-sample oracle. Items without
  options have no jev arm; the oracles use the arms an item has."""
  ids = list(samples)
  fixed = {a: float(np.mean([u_of(*samples[i][arm_for(samples[i], a)]) for i in ids]))
           for a in arms}
  ins, honest = [], []
  for i in ids:
    av = [a for a in arms if a in samples[i]]
    u = {a: u_of(*samples[i][a]) for a in av}
    ins.append(u[best_arm(u, av)])
    hv = []
    for h in (0, 1):
      uh = {a: u_of(*half(*samples[i][a], h)) for a in av}
      uo = {a: u_of(*half(*samples[i][a], 1 - h)) for a in av}
      hv.append(uo[best_arm(uh, av)])
    honest.append(float(np.mean(hv)))
  best_fixed = max(fixed, key=fixed.get)
  return {"n": len(ids), "fixed": {a: round(v, 4) for a, v in fixed.items()},
          "best_fixed": best_fixed, "best_fixed_u": round(fixed[best_fixed], 4),
          "oracle_u": round(float(np.mean(ins)), 4),
          "oracle_split_half_u": round(float(np.mean(honest)), 4)}


def describe(samples: dict[str, dict], ids: list[str]) -> dict:
  arms = sorted({a for i in ids for a in samples[i]}, key=cost_key)
  acc = {a: round(float(np.mean([np.mean(samples[i][a][0]) for i in ids if a in samples[i]])), 4)
         for a in arms}
  tok = {a: round(float(np.mean([np.mean(samples[i][a][1]) for i in ids if a in samples[i]])), 1)
         for a in arms}
  sets = {
      "cot_budgets": ARMS_COT,
      "think_budgets": ARMS_THINK,
      "three_mode_today": ("jev", "direct", "cot_profile"),
      "three_mode_forced256": ("jev", "direct", "cot256"),
      "modes_plus_cot_budgets": ("jev", "direct") + ARMS_COT,
      "modes_plus_think_budgets": ("jev", "direct") + ARMS_THINK,
      "everything": ("jev", "direct") + ARMS_COT + ARMS_THINK,
  }
  sub = {i: samples[i] for i in ids}
  orc = {name: oracle_stats(sub, arms_) for name, arms_ in sets.items()}
  share = {}
  for name in ("cot_budgets", "modes_plus_cot_budgets", "everything"):
    cnt = collections.Counter()
    for i, s in sub.items():
      arms_ = [a for a in sets[name] if a in s]
      cnt[best_arm({a: u_of(*s[a]) for a in arms_}, arms_)] += 1
    share[name] = {a: round(cnt[a] / len(sub), 4) for a in sets[name]}
  return {"n": len(ids), "accuracy": acc, "mean_tokens": tok, "u_optimal_share": share,
          "oracle": orc, "reasoning_helps": reasoning_helps(sub)}


def reasoning_helps(sub: dict) -> dict:
  """Items where cot256 beats both fast modes in accuracy by at least 0.25: how often
  is a shorter budget as accurate, and what is the U-optimal cot budget there."""
  ids = []
  for i, s in sub.items():
    fast = max([np.mean(s[a][0]) for a in ("jev", "direct") if a in s] or [0.0])
    if np.mean(s["cot256"][0]) - fast >= 0.25:
      ids.append(i)
  if not ids:
    return {"n": 0}
  as_good = {a: round(float(np.mean([np.mean(sub[i][a][0]) >= np.mean(sub[i]["cot256"][0])
                                     for i in ids])), 4) for a in ARMS_COT[:-1]}
  cnt = collections.Counter(best_arm({a: u_of(*sub[i][a]) for a in ARMS_COT}, ARMS_COT)
                            for i in ids)
  return {"n": len(ids), "share_of_items": round(len(ids) / len(sub), 4),
          "as_accurate_as_cot256": as_good,
          "u_optimal_cot_budget": {a: round(cnt[a] / len(ids), 4) for a in ARMS_COT},
          "oracle_cot_budgets": oracle_stats({i: sub[i] for i in ids}, ARMS_COT)}


def probe_study(feats: dict[str, np.ndarray], ids: list[str], samples: dict, train: list[int],
                val: list[int]) -> dict:
  """Per-arm linear probes (p correct: logistic on K outcomes; tokens: ridge on log),
  as kwtfs.mode_value.fit, fitted on the train sample and scored on val_v4."""
  from sklearn.linear_model import LogisticRegressionCV, Ridge  # pylint: disable=g-import-not-at-top
  from sklearn.metrics import roc_auc_score  # pylint: disable=g-import-not-at-top
  from sklearn.preprocessing import StandardScaler  # pylint: disable=g-import-not-at-top

  arms = ("jev", "direct") + ARMS_COT + ARMS_THINK
  out = {}
  for name, F in feats.items():
    sc = StandardScaler().fit(F[train])
    Z = sc.transform(F)
    pred = {}
    auroc = {}
    for a in arms:
      tr = [k for k in train if a in samples[ids[k]]]
      X, y, w = [], [], []
      for k in tr:
        c = samples[ids[k]][a][0]
        pc = float(np.mean(c))
        if pc > 0:
          X.append(Z[k]); y.append(1); w.append(pc)
        if pc < 1:
          X.append(Z[k]); y.append(0); w.append(1 - pc)
      if len(set(y)) < 2:
        p = np.full(len(ids), float(y[0]) if y else 0.0)
      else:
        clf = LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1, 1.0], cv=3, scoring="neg_log_loss",
                                   max_iter=3000).fit(np.array(X), y, sample_weight=w)
        p = clf.predict_proba(Z)[:, 1]
      reg = Ridge(alpha=10.0).fit(Z[tr], np.log1p([np.mean(samples[ids[k]][a][1]) for k in tr]))
      t = np.expm1(reg.predict(Z))
      pred[a] = (p, t)
      print(f"[r4] probe {name} {a} {time.strftime('%H:%M:%S')}", flush=True)
      va = [k for k in val if a in samples[ids[k]]]
      yv = np.array([np.mean(samples[ids[k]][a][0]) >= 0.5 for k in va]).astype(int)
      auroc[a] = (round(float(roc_auc_score(yv, p[va])), 4) if 0 < yv.sum() < len(yv) else None)
    routers = {}
    for rname, rarms in (("three_mode", ("jev", "direct", "cot256")),
                         ("cot_budgets", ARMS_COT),
                         ("modes_plus_cot_budgets", ("jev", "direct") + ARMS_COT),
                         ("everything", arms)):
      got, picks = [], collections.Counter()
      for k in val:
        s = samples[ids[k]]
        av = [a for a in rarms if a in s]
        up = {a: pred[a][0][k] - LAMBDA * pred[a][1][k] for a in av}
        pick = max(up, key=up.get)
        picks[pick] += 1
        got.append(u_of(*s[pick]))
      routers[rname] = {"probe_u": round(float(np.mean(got)), 4),
                        "picks": {a: round(picks[a] / len(val), 4) for a in rarms}}
    out[name] = {"auroc_val": auroc, "router_val": routers, "dim": int(F.shape[1])}
  return out


def analyze(args) -> None:
  from kwtfs.data import semantic  # pylint: disable=g-import-not-at-top
  from kwtfs.data.loaders_v4 import dedup_text  # pylint: disable=g-import-not-at-top

  items = {it.id: it for it in schema.read(args.items)}
  runs = pathlib.Path(args.runs)
  report = {"design": {"lambda": LAMBDA, "k": K, "temperature": TEMPERATURE,
                       "cot_budgets": COT_BUDGETS, "think_budgets": THINK_BUDGETS,
                       "force_tokens": FORCE_TOKENS, "cot_suffix": COT_SUFFIX,
                       "think_cut_suffix": THINK_CUT, "think_closed_suffix": THINK_CLOSED,
                       "items": len(items),
                       "train_sample": sum(it.split != "val_v4" for it in items.values()),
                       "val_v4": sum(it.split == "val_v4" for it in items.values())},
            "sizes": {}}

  def no_model(texts):
    raise SystemExit(f"{len(texts)} texts are not in the MiniLM cache")
  emb = semantic.CachedEmbedder(no_model, args.embed_cache)

  for size in (args.sizes or SIZES):
    bpath = runs / size / "budget.jsonl"
    if not bpath.exists():
      continue
    want = set(items)
    prof = collections.defaultdict(dict)
    with open(pathlib.Path(args.profiles) / f"{size}.jsonl", encoding="utf-8") as fh:
      for line in fh:
        if line[8:line.index('"', 8)] not in want:  # rows start with {"id": "<id>"
          continue
        r = json.loads(line)
        prof[r["id"]][r["mode"]] = r  # later rows (top-ups) replace earlier ones
    rows = [json.loads(line) for line in bpath.read_text(encoding="utf-8").splitlines()]
    samples = {r["id"]: arm_samples(r, prof[r["id"]]) for r in rows if r["id"] in prof}
    ids = sorted(samples)
    tr_ids = [i for i in ids if items[i].split != "val_v4"]
    va_ids = [i for i in ids if items[i].split == "val_v4"]
    rep = {"train_sample": describe(samples, tr_ids), "val_v4": describe(samples, va_ids)}
    think_stats = {}
    by_id = {r["id"]: r for r in rows}
    for i in ids:
      for rec in by_id[i]["think"]:
        think_stats.setdefault("closed", []).append(rec["think_len"] is not None)
        if rec["think_len"] is not None:
          think_stats.setdefault("len", []).append(rec["think_len"])
    cot = [rec for i in ids for rec in by_id[i]["cot"]]
    cut = [rec["b"]["256"] for rec in cot if rec["b"]["256"]["how"] == "forced"]
    rep["cot_hit_256_share"] = round(len(cut) / len(cot), 4)
    rep["cot_forced_at_256_accuracy"] = round(float(np.mean([r["correct"] for r in cut])), 4)
    rep["cot_natural_len_median"] = float(np.median([rec["n"] for rec in cot if rec["finished"]]))
    genre = collections.defaultdict(collections.Counter)
    for i in tr_ids:
      genre[items[i].genre][best_arm({a: u_of(*samples[i][a]) for a in ARMS_COT}, ARMS_COT)] += 1
    rep["train_u_optimal_cot_budget_by_genre"] = {
        g: {"n": sum(c.values()), **{a: round(c[a] / sum(c.values()), 3) for a in ARMS_COT}}
        for g, c in sorted(genre.items())}
    rep["think_closed_within_512"] = round(float(np.mean(think_stats["closed"])), 4)
    rep["think_len_median_when_closed"] = (float(np.median(think_stats["len"]))
                                          if think_stats.get("len") else None)
    hpath = runs / size / "hidden.npz"
    if hpath.exists():
      z = np.load(hpath)
      pos = {str(x): k for k, x in enumerate(z["ids"])}
      H = z["H"][[pos[i] for i in ids]].astype(np.float32)
      E = emb([dedup_text(items[i]) for i in ids]).astype(np.float32)
      train = [k for k, i in enumerate(ids) if items[i].split != "val_v4"]
      val = [k for k, i in enumerate(ids) if items[i].split == "val_v4"]
      rep["probe"] = probe_study({"minilm": E, "hidden": H}, ids, samples, train, val)
      hi = runs / size / "hidden_info.json"
      if hi.exists():
        rep["probe"]["hidden_info"] = json.loads(hi.read_text())
    report["sizes"][size] = rep
    print(f"[r4] {size}: done", flush=True)
  pathlib.Path(args.out).write_text(json.dumps(report, indent=1))
  print(f"[r4] -> {args.out}")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("cmd", choices=["sample", "hidden", "check-hidden", "gen", "analyze", "merge"])
  ap.add_argument("--pool", default="data/kwtfs/v4/train/train_pool.jsonl")
  ap.add_argument("--val", default="data/kwtfs/v4/val_v4.jsonl")
  ap.add_argument("--items", default="runs/r4/items.jsonl")
  ap.add_argument("--write")
  ap.add_argument("--model")
  ap.add_argument("--out")
  ap.add_argument("--dtype", default="bfloat16")
  ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
  ap.add_argument("--n", type=int, default=16)
  ap.add_argument("--chunk", type=int, default=256)
  ap.add_argument("--limit", type=int, default=0)
  ap.add_argument("--gcs")
  ap.add_argument("--runs", default="runs/r4")
  ap.add_argument("--sizes", nargs="*", help="analyze: these sizes only (default all)")
  ap.add_argument("--merge", nargs="*", help="merge: per-size reports into --out")
  ap.add_argument("--profiles", default="runs/full-v4")
  ap.add_argument("--embed-cache", default="data/kwtfs/v4/embeddings_cache.npz")
  args = ap.parse_args()
  if args.cmd == "sample":
    pool = schema.read(args.pool)
    val = [it for it in schema.read(args.val) if it.split == "val_v4"]
    chosen = stratified(pool, N_TRAIN)
    # similar prompt lengths share a batch
    rows = sorted(chosen + val, key=lambda it: len(it.question) + sum(map(len, it.options or [])))
    pathlib.Path(args.write).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.write).write_text("".join(it.to_json() + "\n" for it in rows), encoding="utf-8")
    print(f"[r4] {len(chosen)} train-pool + {len(val)} val_v4 items -> {args.write}")
    print(json.dumps(collections.Counter(it.source for it in chosen).most_common()))
  elif args.cmd == "hidden":
    run_hidden(args)
  elif args.cmd == "check-hidden":
    check_hidden(args)
  elif args.cmd == "gen":
    run_gen(args)
  elif args.cmd == "merge":  # per-size analyze runs (they can run in parallel) -> one report
    parts = [json.loads(pathlib.Path(f).read_text()) for f in args.merge]
    out = parts[0]
    for p in parts[1:]:
      out["sizes"].update(p["sizes"])
    out["sizes"] = {s: out["sizes"][s] for s in SIZES if s in out["sizes"]}
    pathlib.Path(args.out).write_text(json.dumps(out, indent=1))
  else:
    analyze(args)


if __name__ == "__main__":
  main()
