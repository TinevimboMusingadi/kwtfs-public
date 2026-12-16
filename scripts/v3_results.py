"""v3 (Qwen3-8B) result tables and statistics, from the evaluation completions.

    python scripts/v3_results.py --runs runs/v3-eval-8b-a runs/v3-eval-8b-b \
        --items data/kwtfs/labelled_8b.jsonl --out runs/v3_results.json

For each split (test, ood, ood_hard) and each adapter: accuracy, mean generated tokens,
utility and mode mix, under `auto` and forced `cot`. Then, per arm (e2, e3b, e7):
seed mean / sd / min / max, and for E3b vs E2:
  * paired bootstrap over questions of the seed-averaged auto accuracy and utility;
  * an exact one-sided permutation test over seeds (all ways to split the pooled seeds).
Every completion is re-scored with kwtfs.eval.report.load, as in v2.
"""

import argparse
import collections
import itertools
import json
import pathlib
import statistics as st
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from kwtfs import format as fmt  # noqa: E402
from kwtfs.eval import report  # noqa: E402

LAM = report.LAM


def load(run_dirs, split, items):
  """name -> control -> id -> (correct, tokens, first_mode). Like report.load, but the
  split must match exactly: report.load's glob for "ood" also picks up "ood_hard" files."""
  out = {}
  for d in run_dirs:
    for sub in sorted(pathlib.Path(d).iterdir()):
      if not sub.is_dir():
        continue
      for control in ("auto", "jev", "direct", "cot"):
        f = sub / f"completions_{split}_{control}.jsonl"
        if not f.exists():
          continue
        rows = {}
        for line in f.open(encoding="utf-8"):
          r = json.loads(line)
          it = items[r["id"]]
          p = fmt.parse_tagged(r["completion"], len(it["options"]), control)
          ok = p.valid and fmt.is_correct(p.trace, str(it["gold"]), it["options"])
          rows[r["id"]] = (ok, r["tokens"], p.trace.first_mode)
        out.setdefault(sub.name, {})[control] = rows
  return out


def arm_of(name):
  import re  # pylint: disable=g-import-not-at-top
  return re.sub(r"[_-]s\d+$", "", name)  # e3b_s0 (v3) and e3b-s0 (v4)


def summarise(rows):
  """rows: id -> (correct, tokens, first_mode)."""
  ids = sorted(rows)
  acc = float(np.mean([rows[i][0] for i in ids]))
  tok = float(np.mean([rows[i][1] for i in ids]))
  modes = collections.Counter(rows[i][2] or "none" for i in ids)
  return {"n": len(ids), "acc": round(acc, 4), "tokens": round(tok, 2), "utility": round(acc - LAM * tok, 4),
          "mix": {m: round(modes.get(m, 0) / len(ids), 3) for m in ("jev", "direct", "cot")}}


def perm_test(a, b):
  """Exact one-sided p that mean(a) - mean(b) is this large under random seed relabelling."""
  pooled, k = a + b, len(a)
  obs = st.mean(a) - st.mean(b)
  diffs = []
  for idx in itertools.combinations(range(len(pooled)), k):
    x = [pooled[i] for i in idx]
    y = [pooled[i] for i in range(len(pooled)) if i not in idx]
    diffs.append(st.mean(x) - st.mean(y))
  return round(sum(d >= obs - 1e-12 for d in diffs) / len(diffs), 4)


def compare(arms, per, data, a_arm, b_arm):
  """a_arm - b_arm: seed-mean difference, exact permutation p over seeds, paired bootstrap."""
  if a_arm not in arms or b_arm not in arms:
    return {}
  a = [per[n]["auto"]["acc"] for n in arms[a_arm]]
  b = [per[n]["auto"]["acc"] for n in arms[b_arm]]
  comp = {f"{a_arm}_minus_{b_arm}_acc_seedmean": round(st.mean(a) - st.mean(b), 4),
          "perm_p_one_sided": perm_test(a, b) if len(a) > 1 and len(b) > 1 else None}
  ids = sorted(set.intersection(*(set(data[n]["auto"]) for n in arms[a_arm] + arms[b_arm])))
  mean_ok = lambda names: np.mean([[data[n]["auto"][i][0] for i in ids] for n in names], axis=0)
  mean_u = lambda names: np.mean([[data[n]["auto"][i][0] - LAM * data[n]["auto"][i][1] for i in ids]
                                  for n in names], axis=0)
  comp["paired_acc"] = [round(x, 4) for x in report.boot_diff(mean_ok(arms[a_arm]), mean_ok(arms[b_arm]))]
  comp["paired_utility"] = [round(x, 4) for x in report.boot_diff(mean_u(arms[a_arm]), mean_u(arms[b_arm]))]
  comp["n_items"] = len(ids)
  return comp


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--runs", nargs="+", required=True)
  ap.add_argument("--items", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--splits", nargs="+", default=["test", "ood", "ood_hard"],
                  help="v4 adds test_v4 and ood_v4")
  ap.add_argument("--compare", nargs="*", default=[],
                  help="extra arm pairs a:b (a - b, one-sided a > b), e.g. e3bh:e2")
  args = ap.parse_args()
  items = {}
  with open(args.items, encoding="utf-8") as handle:
    for line in handle:
      r = json.loads(line)
      items[r["id"]] = r
  res = {}
  for split in args.splits:
    data = load(args.runs, split, items)  # name -> control -> id -> (ok, tok, mode)
    per = {name: {c: summarise(rows) for c, rows in ctl.items() if c in ("auto", "cot")}
           for name, ctl in data.items()}
    arms = collections.defaultdict(list)
    for name in per:
      if "auto" in per[name]:
        arms[arm_of(name)].append(name)
    seeds = {}
    for arm, names in arms.items():
      accs = [per[n]["auto"]["acc"] for n in names]
      toks = [per[n]["auto"]["tokens"] for n in names]
      seeds[arm] = {"models": names, "acc_mean": round(st.mean(accs), 4),
                    "acc_sd": round(st.stdev(accs), 4) if len(accs) > 1 else None,
                    "acc_min": min(accs), "acc_max": max(accs), "tokens_mean": round(st.mean(toks), 2),
                    "cot_acc_mean": (round(st.mean(cots), 4) if (cots := [per[n]["cot"]["acc"] for n in names
                                                                       if "cot" in per[n]]) else None)}
    comp = compare(arms, per, data, "e3b", "e2")
    res[split] = {"per_model": per, "per_arm": seeds, "e3b_vs_e2": comp}
    for pair in args.compare:
      a_arm, b_arm = pair.split(":")
      res[split][f"{a_arm}_vs_{b_arm}"] = compare(arms, per, data, a_arm, b_arm)
  pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
  for split, r in res.items():
    print(f"\n== {split}")
    for arm, s in sorted(r["per_arm"].items()):
      print(f"  {arm:5s} auto acc {s['acc_mean']:.3f} sd {s['acc_sd']} [{s['acc_min']:.3f}-{s['acc_max']:.3f}] "
            f"tokens {s['tokens_mean']:.1f} | forced cot {s['cot_acc_mean']}  ({len(s['models'])} models)")
    for key, comp in r.items():
      if "_vs_" in key and comp:
        print(f"  {key}: {comp}")


if __name__ == "__main__":
  main()
