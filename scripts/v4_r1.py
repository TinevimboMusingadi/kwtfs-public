"""R1: choose the GRPO stopping step on validation, then report test at that step.

    # 1. choose: val curves and the chosen step per (size, arm)
    python scripts/v4_r1.py select --size 4B --items val_labelled.jsonl --runs runs/r1/v4r1-val-4b-* \
        --out r1_select_4B.json
    # R2 (steps before 25): candidates 0 (SFT), 5-50, seeds 0-2, no R1 stand-ins
    python scripts/v4_r1.py select --size 4B --steps 0 5 10 15 20 25 30 40 50 --seeds 3 --no-stand-in ...
    # 2. test at the chosen steps (E3b vs E2, each arm vs SFT)
    python scripts/v4_r1.py test --size 4B --items labelled.jsonl --select r1_select_4B.json \
        --runs <eval run dirs holding the chosen-step and SFT completions> --out r1_test_4B.json

Adapter names, in any run directory: <size>-<arm>-s<seed>-at<step> (R1), <arm>at<step>-s<seed>
(follow-up A), <arm>-s<seed> (step 150, the end-of-run lora.npz) and sft / <size>-sft (step 0).

Protocol (docs/v4-results.md, "Stopping step chosen on validation"):
  * a step without a committed checkpoint for a seed is stood in for by that seed's nearest
    committed step, the earlier one on a tie (STAND_IN);
  * the chosen step is the one with the highest mean val_v4 accuracy over the 5 seeds under
    auto control; ties go to the earlier step;
  * separation check: paired bootstrap 95% CI, over val_v4 questions, of the seed-averaged
    accuracy at the chosen step minus the runner-up. If it includes zero, val_v4 cannot
    separate them, and the same rule is applied on val_v4 + v3 val (the largest clean
    held-out set); that choice is then final.
Statistics as in scripts/v3_results.py and scripts/v4_steps.py.

R3 (4B with a fast-heavy RL pool) uses the same rule on its own checkpoints:
    python scripts/v4_r1.py select --size 4B --steps 5 10 15 20 25 30 40 50 --stand-in '{}' ...
--steps replaces the candidate steps and --stand-in (JSON {"<arm>-s<seed>-at<step>": step})
replaces the R1 stand-ins.
"""

import argparse
import json
import pathlib
import re
import statistics as st
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import v3_results as v3  # noqa: E402
from kwtfs.eval import report  # noqa: E402

STEPS = (25, 50, 75, 100, 125, 150)
SEEDS = range(5)
# (size, arm, seed, step) -> committed step used instead (no commit_success.txt at that step)
STAND_IN = {("1.7B", "e2", 3, 100): 75, ("1.7B", "e3b", 0, 100): 75, ("1.7B", "e3b", 3, 75): 50,
            ("4B", "e2", 4, 75): 50, ("4B", "e3b", 3, 100): 75}
NAME = re.compile(r"(?:(?:1p7b|4b|8b)-)?(?P<arm>e2|e3b|sft)(?:at(?P<a>\d+))?(?:-s(?P<seed>\d))?"
                  r"(?:-at(?P<b>\d+))?")


def parse(name):
  """adapter name -> (arm, seed, step) or None; sft is step 0, a plain <arm>-s<seed> step 150."""
  m = NAME.fullmatch(name)
  if not m:
    return None
  if m["arm"] == "sft":
    return ("sft", None, 0)
  return (m["arm"], int(m["seed"]), int(m["a"] or m["b"] or 150))


def collect(runs, split, items):
  """(arm, seed, step) -> id -> (correct, tokens, first_mode), auto control."""
  data = v3.load(runs, split, items)
  out = {}
  for name, ctl in data.items():
    key = parse(name)
    if key and "auto" in ctl:
      out[key] = ctl["auto"]
  return out


def set_protocol(steps=None, stand_in=None, size=None):
  """Override the candidate steps and the stand-ins (R3); R1 defaults otherwise."""
  global STEPS, STAND_IN  # pylint: disable=global-statement
  if steps:
    STEPS = tuple(steps)
  if stand_in is not None:
    STAND_IN = {}
    for name, use in json.loads(stand_in).items():
      arm, seed, step = parse(name)
      STAND_IN[(size, arm, seed, step)] = int(use)


def models_at(size, arm, step):
  if step == 0:  # R2: the SFT start as a candidate; every seed is the same adapter
    return [("sft", None, 0) for _ in SEEDS]
  return [(arm, s, STAND_IN.get((size, arm, s, step), step)) for s in SEEDS]


def seed_avg(data, keys, ids):
  return np.mean([[data[k][i][0] for i in ids] for k in keys], axis=0)


def curve(data, size, arm):
  out = {}
  for step in STEPS:
    keys = models_at(size, arm, step)
    if not all(k in data for k in keys):
      continue
    per = [v3.summarise(data[k]) for k in keys]
    accs = [p["acc"] for p in per]
    out[step] = {"acc_mean": round(st.mean(accs), 4), "acc_sd": round(st.stdev(accs), 4),
                 "tokens_mean": round(st.mean(p["tokens"] for p in per), 2),
                 "cot_share_mean": round(st.mean(p["mix"]["cot"] for p in per), 3),
                 "per_seed": [p["acc"] for p in per], "n": per[0]["n"],
                 "models": [f"{a}-s{s}-at{t}" for a, s, t in keys]}
  return out


def choose(cur, data, size, arm, ids):
  """Rule: highest mean accuracy, ties to the earlier step; plus the separation check."""
  order = sorted(cur, key=lambda s: (-cur[s]["acc_mean"], s))
  best, second = order[0], order[1]
  diff = report.boot_diff(seed_avg(data, models_at(size, arm, best), ids),
                          seed_avg(data, models_at(size, arm, second), ids))
  return {"step": best, "runner_up": second, "best_minus_runner_up": [round(x, 4) for x in diff],
          "separated": bool(diff[1] > 0)}


def cmd_select(args, items):
  val = collect(args.runs, "val_v4", items)
  v3val = collect(args.runs, "val", items)
  pooled = {k: {**val[k], **v3val.get(k, {})} for k in val}
  res = {"size": args.size, "stand_in": {f"{a}-s{s}-at{t}": u for (z, a, s, t), u in STAND_IN.items()
                                         if z == args.size}}
  if ("sft", None, 0) in val:
    res["sft"] = {name: v3.summarise(d[("sft", None, 0)])
                  for name, d in (("val_v4", val), ("val", v3val), ("pooled", pooled))
                  if ("sft", None, 0) in d}
  for arm in args.arms:
    cur = {"val_v4": curve(val, args.size, arm), "val": curve(v3val, args.size, arm),
           "pooled": curve(pooled, args.size, arm)}
    pick = choose(cur["val_v4"], val, args.size, arm,
                  sorted(set.intersection(*(set(val[k]) for k in val))))
    out = {"curve": cur, "val_v4_choice": pick}
    if pick["separated"]:
      out["chosen_step"], out["chosen_on"] = pick["step"], "val_v4"
    else:
      pool = choose(cur["pooled"], pooled, args.size, arm,
                    sorted(set.intersection(*(set(pooled[k]) for k in pooled))))
      out["pooled_choice"] = pool
      out["chosen_step"], out["chosen_on"] = pool["step"], "val_v4+val"
    res[arm] = out
  pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
  print(f"== {args.size}  SFT val_v4 {res.get('sft', {}).get('val_v4', {}).get('acc')}")
  for arm in args.arms:
    r = res[arm]
    for step, c in r["curve"]["val_v4"].items():
      p = r["curve"]["pooled"].get(step, {})
      print(f"  {arm} step {step:>3}: val_v4 {c['acc_mean']:.3f}±{c['acc_sd']:.3f} ({c['tokens_mean']:.0f} tok)"
            f"  val+v3val {p.get('acc_mean', float('nan')):.3f}")
    print(f"  {arm}: chosen {r['chosen_step']} on {r['chosen_on']}; val_v4 {r['val_v4_choice']}"
          + (f"; pooled {r['pooled_choice']}" if "pooled_choice" in r else ""))


def cmd_test(args, items):
  sel = json.loads(pathlib.Path(args.select).read_text())
  res = {"size": args.size, "chosen": {a: sel[a]["chosen_step"] for a in ("e2", "e3b")}}
  for split in args.splits:
    data = collect(args.runs, split, items)
    sft = data[("sft", None, 0)]
    sft_s = v3.summarise(sft)
    row = {"sft": {"acc": sft_s["acc"], "tokens": sft_s["tokens"]}}
    keys = {a: models_at(args.size, a, res["chosen"][a]) for a in ("e2", "e3b")}
    for arm, ks in keys.items():
      missing = [k for k in ks if k not in data]
      if missing:
        raise SystemExit(f"{split}: no completions for {missing}")
      per = [v3.summarise(data[k]) for k in ks]
      accs = [p["acc"] for p in per]
      ids = sorted(set(sft).intersection(*(set(data[k]) for k in ks)))
      row[arm] = {"step": res["chosen"][arm], "acc_mean": round(st.mean(accs), 4),
                  "acc_sd": round(st.stdev(accs), 4), "acc_min": min(accs), "acc_max": max(accs),
                  "tokens_mean": round(st.mean(p["tokens"] for p in per), 2),
                  "mix_mean": {m: round(st.mean(p["mix"][m] for p in per), 3)
                               for m in ("jev", "direct", "cot")},
                  "per_seed": accs,
                  "minus_sft_paired": [round(x, 4) for x in report.boot_diff(
                      seed_avg(data, ks, ids), np.array([sft[i][0] for i in ids], float))],
                  "seeds_above_sft": sum(a > sft_s["acc"] for a in accs)}
    ids = sorted(set.intersection(*(set(data[k]) for k in keys["e2"] + keys["e3b"])))
    row["e3b_minus_e2"] = {
        "paired_acc": [round(x, 4) for x in report.boot_diff(seed_avg(data, keys["e3b"], ids),
                                                             seed_avg(data, keys["e2"], ids))],
        "perm_p_one_sided": v3.perm_test(row["e3b"]["per_seed"], row["e2"]["per_seed"]),
        "n_items": len(ids)}
    res[split] = row
  pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
  print(f"== {args.size} chosen steps {res['chosen']}")
  for split in args.splits:
    r = res[split]
    d = r["e3b_minus_e2"]
    print(f"  {split}: SFT {r['sft']['acc']:.3f} ({r['sft']['tokens']:.0f}) | "
          + " | ".join(f"{a}@{r[a]['step']} {r[a]['acc_mean']:.3f}±{r[a]['acc_sd']:.3f} "
                       f"({r[a]['tokens_mean']:.0f}) vsSFT {r[a]['minus_sft_paired']}"
                       for a in ("e2", "e3b"))
          + f" | E3b-E2 {d['paired_acc']} p={d['perm_p_one_sided']}")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("cmd", choices=["select", "test"])
  ap.add_argument("--size", required=True, choices=["1.7B", "4B", "8B"])
  ap.add_argument("--runs", nargs="+", required=True)
  ap.add_argument("--items", required=True)
  ap.add_argument("--select")
  ap.add_argument("--out", required=True)
  ap.add_argument("--splits", nargs="+", default=["test", "ood", "ood_hard", "test_v4", "ood_v4"])
  ap.add_argument("--steps", nargs="+", type=int, help="candidate steps (default R1's 25-150); "
                  "0 makes the SFT start a candidate (R2)")
  ap.add_argument("--stand-in", help='JSON {"<arm>-s<seed>-at<step>": committed step} (default: R1\'s)')
  ap.add_argument("--seeds", type=int, help="number of seeds, 0..n-1 (default 5)")
  ap.add_argument("--arms", nargs="+", default=["e2", "e3b"], help="select: arms to choose for")
  ap.add_argument("--no-stand-in", action="store_true", help="drop R1's stand-in table (R2 runs)")
  args = ap.parse_args()
  global SEEDS  # pylint: disable=global-statement
  set_protocol(args.steps, args.stand_in, args.size)
  if args.seeds:
    SEEDS = range(args.seeds)
  if args.no_stand_in:
    STAND_IN.clear()
  items = {}
  with open(args.items, encoding="utf-8") as handle:
    for line in handle:
      r = json.loads(line)
      items[r["id"]] = r
  (cmd_select if args.cmd == "select" else cmd_test)(args, items)


if __name__ == "__main__":
  main()
