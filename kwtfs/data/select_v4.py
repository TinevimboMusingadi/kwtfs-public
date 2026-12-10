"""v4 stage B10: select the training pool, split it, and build the training files.

    python -m kwtfs.data.select_v4 --profiles runs/full-v4 --items data/kwtfs/v4/full_ladder.jsonl \
        --out data/kwtfs/v4/train --report docs/data/v4_selection.json

Spec: docs/v4-data-plan.md sections 9.3 and 10 (knowing-when-to-think-fast-slow).

Per item and ladder size (profiles from kwtfs.data.profile_vllm):
- utilities and label as in kwtfs.data.labels, with jev scored by the soft p_gold
  (plan section 2), so the RL label and the selection agree with the profile report;
- stable: the labels from the even and odd sample halves agree with the full label;
- class: "fast" (jev or direct clearly best: margin >= 0.05 and stable), "cot"
  (cot clearly best), otherwise "contested";
- flip: stable, clear labels that differ between at least two ladder sizes;
- pure tie: accuracy within 0.05 across modes at every size.

Selection (deterministic, no randomness beyond hashed ids):
1. Group each pool item by its classes at the trained sizes (1.7B, 4B, 8B):
   flip, fast, cot, contested. Target: a third fast, a third cot, a third
   flip + contested. Fast items run short at 4B and 8B; generator and procedural
   items are taken first among them, and the shortfall is reported.
2. Within a group, strata are source x skill. Each stratum is ordered by signal
   (max over sizes of margin x stable, +0.1 for flips) with every seventh slot
   taken from the low-signal end, so about 15% of the pool is not hard cases.
   Strata interleave by fractional rank, so each takes its share.
3. Caps while filling: source <= 20%, pure ties <= 15%, fast anchors (sources
   whose items are >= 90% jev-clear at 4B) <= 5%.
4. Split 5/8 SFT, 3/8 RL per source x group by hashed id. RL items whose prompt
   exceeds 448 tokens (the 4B GRPO limit) move to SFT.

Files per trained size s, under --out:
  sft_<s>.jsonl   kwtfs.data.sft_data examples; CoT bodies self-distilled from
                  that size's own profiled CoT samples (shortest correct, faithful)
  rl_<s>.jsonl    RL prompts: item + that size's label + cross-fitted probe
                  utilities (kwtfs.mode_value.annotate, 5 folds over SFT+RL items)
  train_pool.jsonl  the selected items with split sft/rl
  MANIFEST.sha256 hashes of every file written

Probe features: MiniLM sentence embeddings of the question and options
(kwtfs.data.semantic), not the Qwen3-4B hidden state v3 used; that needs a TPU
pass. The probe report (val_v4) shows how far this costs routing quality.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib

import numpy as np

from kwtfs import format as fmt
from kwtfs.data import labels, schema

SIZES = ("0.6B", "1.7B", "4B", "8B")
TRAINED = ("1.7B", "4B", "8B")
TIE = labels.TIE
TARGET = 15000
SOURCE_CAP, TIE_CAP, ANCHOR_CAP = 0.20, 0.15, 0.05
LOW_SIGNAL_EVERY = 7  # one slot in seven from the low-signal end (~15%)
SFT_SHARE = 5 / 8
MAX_PROMPT_TOKENS = 448
GROUPS = ("fast", "cot", "flip", "contested")


def _h(s: str) -> str:
  return hashlib.sha1(s.encode()).hexdigest()


def load_profiles(path) -> dict[str, dict[str, dict]]:
  """kwtfs.data.labels.load_profiles, with jev scored by the soft p_gold."""
  prof: dict[str, dict[str, dict]] = collections.defaultdict(dict)
  with open(path, encoding="utf-8") as fh:
    for line in fh:
      r = json.loads(line)
      if r["mode"] == "jev":
        rec = {"correct": [r["p_gold"]], "tokens": [1]}
      else:  # texts are read separately (traces); keep memory small
        rec = {"correct": r["correct"], "tokens": r["tokens"]}
      prof[r["id"]][r["mode"]] = rec  # later rows (top-ups) replace earlier ones
  return prof


def item_stats(modes: dict) -> dict:
  lab = labels.label(labels.utilities(modes))
  halves = [labels.label(labels.utilities(modes, half=h))["suggested"] for h in (0, 1)]
  stable = halves[0] == halves[1] == lab["suggested"]
  clear = stable and not lab["ambiguous"]
  cls = ("cot" if lab["suggested"] == "cot" else "fast") if clear else "contested"
  p = lab["p"].values()
  return {"best": lab["suggested"], "gap": lab["gap"], "stable": stable, "clear": clear,
          "cls": cls, "prange": max(p) - min(p)}


def describe(stats: dict[str, dict]) -> dict:
  clear = {stats[s]["best"] for s in SIZES if stats[s]["clear"]}
  trained = {stats[s]["cls"] for s in TRAINED}
  flip = len(clear) > 1
  if flip or {"fast", "cot"} <= trained:
    group = "flip"
  elif "fast" in trained:
    group = "fast"
  elif "cot" in trained:
    group = "cot"
  else:
    group = "contested"
  return {"group": group, "flip": flip,
          "pure_tie": all(stats[s]["prange"] <= TIE for s in SIZES),
          "signal": max(stats[s]["gap"] * stats[s]["stable"] for s in SIZES) + 0.1 * flip}


def stratum_order(ids: list[str], signal: dict[str, float]) -> list[str]:
  """Highest signal first, with every LOW_SIGNAL_EVERY-th slot from the bottom."""
  desc = sorted(ids, key=lambda i: (-signal[i], _h(i)))
  lo, hi, out = len(desc) - 1, 0, []
  while hi <= lo:
    if (len(out) + 1) % LOW_SIGNAL_EVERY == 0:
      out.append(desc[lo]); lo -= 1
    else:
      out.append(desc[hi]); hi += 1
  return out


def select(items: dict, info: dict, anchors: set[str], target: int = TARGET):
  pool = [i for i in info if items[i].split == "pool"]
  cap = {"source": int(SOURCE_CAP * target), "tie": int(TIE_CAP * target),
         "anchor": int(ANCHOR_CAP * target)}
  quota = {"fast": target // 3, "cot": target // 3}
  quota["mixed"] = target - quota["fast"] - quota["cot"]
  chosen, n_src = [], collections.Counter()
  n_tie = n_anchor = 0
  shortfall = {}

  def fill(candidates: list[str], want: int, prefer=None) -> int:
    nonlocal n_tie, n_anchor
    strata = collections.defaultdict(list)
    for i in candidates:
      strata[(items[i].source, items[i].skill)].append(i)
    signal = {i: info[i]["signal"] for i in candidates}
    ranked = []
    for members in strata.values():
      order = stratum_order(members, signal)
      ranked += [((k + 0.5) / len(order), i) for k, i in enumerate(order)]
    ranked.sort(key=lambda x: (0 if prefer and prefer(x[1]) else 1, x[0], _h(x[1])))
    got = 0
    for _, i in ranked:
      if got >= want:
        break
      it, d = items[i], info[i]
      if n_src[it.source] >= cap["source"]:
        continue
      if d["pure_tie"] and n_tie >= cap["tie"]:
        continue
      if it.source in anchors and n_anchor >= cap["anchor"]:
        continue
      chosen.append(i); n_src[it.source] += 1; got += 1
      n_tie += d["pure_tie"]; n_anchor += it.source in anchors
    return got

  by_group = collections.defaultdict(list)
  for i in pool:
    by_group[info[i]["group"]].append(i)
  generated = lambda i: items[i].source_split == "generated"
  for g in ("fast", "cot"):
    got = fill(by_group[g], quota[g], prefer=generated if g == "fast" else None)
    if got < quota[g]:
      shortfall[g] = quota[g] - got
  # flips first, then contested items, fill the last third and any shortfall
  rest = target - len(chosen)
  got = fill(by_group["flip"], rest)
  fill(by_group["contested"], rest - got)
  return chosen, shortfall


def split(chosen: list[str], items: dict, info: dict, prompt_tokens) -> tuple[set, set, int]:
  strata = collections.defaultdict(list)
  for i in chosen:
    strata[(items[i].source, info[i]["group"])].append(i)
  sft, rl = set(), set()
  for members in strata.values():
    members.sort(key=lambda i: _h("split:" + i))
    k = round(SFT_SHARE * len(members))
    sft.update(members[:k]); rl.update(members[k:])
  long = {i for i in rl if prompt_tokens(items[i]) > MAX_PROMPT_TOKENS}
  return sft | long, rl - long, len(long)


def mix(ids, stats_s) -> dict:
  n = len(ids) or 1
  cls = collections.Counter(stats_s[i]["cls"] for i in ids)
  best = collections.Counter(stats_s[i]["best"] for i in ids)
  clear = [i for i in ids if not stats_s[i]["gap"] < TIE]
  return {"class_share": {c: round(cls[c] / n, 3) for c in ("fast", "cot", "contested")},
          "label_share": {m: round(best[m] / n, 3) for m in labels.MODES},
          "stability_non_ambiguous": round(sum(stats_s[i]["stable"] for i in clear) / max(1, len(clear)), 3)}


def headroom(ids, items, prof_s) -> float:
  """Oracle picks on even samples, scored on odd, minus the best per-genre mode
  (also chosen on even samples)."""
  u0 = {i: labels.utilities(prof_s[i], half=0) for i in ids}
  u1 = {i: labels.utilities(prof_s[i], half=1) for i in ids}
  genre = collections.defaultdict(lambda: collections.defaultdict(list))
  for i in ids:
    for m, v in u0[i].items():
      genre[items[i].genre][m].append(v["u"])
  pick = {g: max(ms, key=lambda m: np.mean(ms[m])) for g, ms in genre.items()}
  oracle = [u1[i][max(u0[i], key=lambda m: u0[i][m]["u"])]["u"] for i in ids]
  lookup = [u1[i][pick[items[i].genre]]["u"] if pick[items[i].genre] in u1[i]
            else max(v["u"] for v in u1[i].values()) for i in ids]
  return round(float(np.mean(oracle) - np.mean(lookup)), 4)


def traces(prof_raw_path) -> dict[str, list[dict]]:
  out = {}
  with open(prof_raw_path, encoding="utf-8") as fh:
    for line in fh:
      r = json.loads(line)
      if r["mode"] == "cot":  # later rows (top-ups) carry all samples
        out[r["id"]] = [{"text": t, "correct": c, "tokens": k}
                        for t, c, k in zip(r["texts"], r["correct"], r["tokens"])]
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--profiles", default="runs/full-v4", help="folder with <size>.jsonl")
  ap.add_argument("--items", default="data/kwtfs/v4/full_ladder.jsonl")
  ap.add_argument("--out", default="data/kwtfs/v4/train")
  ap.add_argument("--report", default="docs/data/v4_selection.json")
  ap.add_argument("--target", type=int, default=TARGET)
  ap.add_argument("--embed-cache", default="data/kwtfs/v4/embeddings_cache.npz")
  ap.add_argument("--tokenizer", default="Qwen/Qwen3-1.7B")
  ap.add_argument("--no-probe", action="store_true")
  args = ap.parse_args()

  from kwtfs import mode_value  # pylint: disable=g-import-not-at-top
  from kwtfs.data import sft_data  # pylint: disable=g-import-not-at-top
  from kwtfs.data.loaders_v4 import dedup_text  # pylint: disable=g-import-not-at-top

  items = {it.id: it for it in schema.read(args.items)}
  prof_dir = pathlib.Path(args.profiles)
  prof = {s: load_profiles(prof_dir / f"{s}.jsonl") for s in SIZES}
  stats = {s: {i: item_stats(prof[s][i]) for i in items if i in prof[s]} for s in SIZES}
  ids = [i for i in items if all(i in stats[s] for s in SIZES)]
  info = {i: describe({s: stats[s][i] for s in SIZES}) for i in ids}

  by_source = collections.defaultdict(list)
  for i in ids:
    if items[i].split == "pool":
      by_source[items[i].source].append(i)
  anchors = {src for src, m in by_source.items()
             if sum(stats["4B"][i]["clear"] and stats["4B"][i]["best"] == "jev" for i in m)
             >= 0.9 * len(m)}

  candidates = collections.Counter(info[i]["group"] for i in ids if items[i].split == "pool")
  chosen, shortfall = select(items, info, anchors, args.target)

  from tokenizers import Tokenizer  # pylint: disable=g-import-not-at-top
  from huggingface_hub import hf_hub_download  # pylint: disable=g-import-not-at-top
  tok = Tokenizer.from_file(hf_hub_download(args.tokenizer, "tokenizer.json"))
  prompt_tokens = lambda it: len(tok.encode(
      fmt.chat_prompt(fmt.render_question(it.question, it.options), "auto")).ids)
  sft_ids, rl_ids, moved = split(chosen, items, info, prompt_tokens)

  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  written = []
  pool_items = []
  for i in sorted(chosen, key=_h):
    it = items[i]
    it.split = "sft" if i in sft_ids else "rl"
    pool_items.append(it)
  path = out / "train_pool.jsonl"
  path.write_text("".join(it.to_json() + "\n" for it in pool_items), encoding="utf-8")
  written.append(path)

  report = {
      "spec": "docs/v4-data-plan.md 9.3 and 10",
      "target": args.target, "selected": len(chosen), "sft": len(sft_ids), "rl": len(rl_ids),
      "rl_moved_to_sft_prompt_over_448": moved,
      "candidates": {g: candidates[g] for g in GROUPS},
      "selected_groups": dict(collections.Counter(info[i]["group"] for i in chosen)),
      "shortfall": shortfall,
      "pure_tie_share": round(sum(info[i]["pure_tie"] for i in chosen) / len(chosen), 3),
      "flip_share": round(sum(info[i]["flip"] for i in chosen) / len(chosen), 3),
      "open_answer_share": round(sum(not items[i].options for i in chosen) / len(chosen), 3),
      "fast_anchor_sources": sorted(anchors),
      "source_share": {k: round(v / len(chosen), 3) for k, v in
                       collections.Counter(items[i].source for i in chosen).most_common()},
      "sizes": {},
  }
  for s in SIZES:
    report["sizes"][s] = {**mix(chosen, stats[s]), "rl": mix(sorted(rl_ids), stats[s]),
                          "headroom_cross_fitted": headroom(chosen, items, prof[s])}

  # probe: MiniLM features, cross-fitted utilities on RL items, quality on val_v4
  if not args.no_probe:
    from kwtfs.data import semantic  # pylint: disable=g-import-not-at-top
    embed = semantic.CachedEmbedder(semantic.Embedder(), args.embed_cache)
    feat_ids = sorted(chosen) + sorted(i for i in ids if items[i].split == "val_v4")
    H = embed([dedup_text(items[i]) for i in feat_ids]).astype(np.float32)
    train_idx = set(range(len(chosen)))
    val_idx = set(range(len(chosen), len(feat_ids)))
  for s in TRAINED:
    traces_s = traces(prof_dir / f"{s}.jsonl")
    data, sft_stats = sft_data.build([items[i] for i in sorted(sft_ids)], prof[s], traces_s)
    path = out / f"sft_{s}.jsonl"
    path.write_text("".join(json.dumps(ex, ensure_ascii=False) + "\n" for ex in data),
                    encoding="utf-8")
    written.append(path)
    report["sizes"][s]["sft_examples"] = sft_stats
    util = {}
    if not args.no_probe:
      util = mode_value.annotate(H, feat_ids, prof[s], train_idx, set(rl_ids))
      model = mode_value.fit(H, feat_ids, prof[s], train_idx)
      report["sizes"][s]["probe_val_v4"] = mode_value.evaluate(
          model, H, feat_ids, prof[s], val_idx, items)
      report["sizes"][s]["probe_val_v4"].pop("probe_mode_share", None)
    path = out / f"rl_{s}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
      for i in sorted(rl_ids, key=_h):
        rec = json.loads(items[i].to_json())
        rec["label"] = labels.label(labels.utilities(prof[s][i]))
        if i in util:
          rec["utilities"] = util[i]
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    written.append(path)
    print(f"[select_v4] {s}: sft {len(data)} examples, rl {len(rl_ids)} rows", flush=True)

  manifest = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in written)
  (out / "MANIFEST.sha256").write_text(manifest)
  report["manifest"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in written}
  pathlib.Path(args.report).write_text(json.dumps(report, indent=1))
  print(json.dumps({k: report[k] for k in ("selected", "sft", "rl", "selected_groups",
                                           "shortfall", "pure_tie_share")}, indent=1))
  for s in SIZES:
    r = report["sizes"][s]
    print(s, r["class_share"], r["label_share"], "headroom", r["headroom_cross_fitted"],
          "probe", (r.get("probe_val_v4") or {}).get("router_utility"))


if __name__ == "__main__":
  main()
