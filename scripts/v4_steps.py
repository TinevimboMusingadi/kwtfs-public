"""4B GRPO at earlier steps: E2 / E3b accuracy and tokens per checkpoint step, vs SFT.

    python scripts/v4_steps.py --items labelled.jsonl --out steps.json \
        --runs runs/v4-eval-4b-{sft,e2,e3b} runs/v4a-eval-4b-* runs/v4a2-eval-4b-*

Adapters are named <arm>at<step>-s<seed> (e2at50-s0); plain <arm>-s<seed> is step 150
(the end-of-run lora.npz) and `sft` is the SFT start. Statistics as in
scripts/v3_results.py: seed mean / sd, exact one-sided permutation test over seeds and
paired bootstrap over questions for E3b - E2; vs SFT, the seed-mean difference, a paired
bootstrap of the seed-averaged arm against SFT, and how many seeds beat SFT.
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


def step_arm(name):
  m = re.fullmatch(r"(e2|e3b)(?:at(\d+))?-s\d+", name)
  return (int(m.group(2) or 150), m.group(1)) if m else None


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--runs", nargs="+", required=True)
  ap.add_argument("--items", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--splits", nargs="+", default=["test", "ood", "ood_hard", "test_v4", "ood_v4"])
  args = ap.parse_args()
  items = {}
  with open(args.items, encoding="utf-8") as handle:
    for line in handle:
      r = json.loads(line)
      items[r["id"]] = r
  res = {}
  for split in args.splits:
    data = v3.load(args.runs, split, items)
    sft = data["sft"]["auto"]
    sft_s = v3.summarise(sft)
    groups = {}
    for name in data:
      key = step_arm(name)
      if key and "auto" in data[name]:
        groups.setdefault(key, []).append(name)
    out = {"sft": {"acc": sft_s["acc"], "tokens": sft_s["tokens"], "mix": sft_s["mix"]}, "steps": {}}
    for step in sorted({s for s, _ in groups}):
      row = {}
      for arm in ("e2", "e3b"):
        names = sorted(groups.get((step, arm), []))
        if not names:
          continue
        per = {n: v3.summarise(data[n]["auto"]) for n in names}
        accs = [per[n]["acc"] for n in names]
        ids = sorted(set(sft).intersection(*(set(data[n]["auto"]) for n in names)))
        arm_ok = np.mean([[data[n]["auto"][i][0] for i in ids] for n in names], axis=0)
        row[arm] = {"models": names, "acc_mean": round(st.mean(accs), 4),
                    "acc_sd": round(st.stdev(accs), 4) if len(accs) > 1 else None,
                    "acc_min": min(accs), "acc_max": max(accs),
                    "tokens_mean": round(st.mean(per[n]["tokens"] for n in names), 2),
                    "mix_mean": {m: round(st.mean(per[n]["mix"][m] for n in names), 3)
                                 for m in ("jev", "direct", "cot")},
                    "per_seed": {n: {"acc": per[n]["acc"], "tokens": per[n]["tokens"]} for n in names},
                    "minus_sft_acc": round(st.mean(accs) - sft_s["acc"], 4),
                    "minus_sft_paired": [round(x, 4) for x in report.boot_diff(
                        arm_ok, np.array([sft[i][0] for i in ids], float))],
                    "seeds_above_sft": sum(a > sft_s["acc"] for a in accs)}
      if "e2" in row and "e3b" in row:
        a = [row["e3b"]["per_seed"][n]["acc"] for n in row["e3b"]["models"]]
        b = [row["e2"]["per_seed"][n]["acc"] for n in row["e2"]["models"]]
        names = row["e3b"]["models"] + row["e2"]["models"]
        ids = sorted(set.intersection(*(set(data[n]["auto"]) for n in names)))
        mean_ok = lambda ns: np.mean([[data[n]["auto"][i][0] for i in ids] for n in ns], axis=0)
        row["e3b_minus_e2"] = {
            "acc_seedmean": round(st.mean(a) - st.mean(b), 4),
            "paired_acc": [round(x, 4) for x in report.boot_diff(mean_ok(row["e3b"]["models"]),
                                                                 mean_ok(row["e2"]["models"]))],
            "perm_p_one_sided": v3.perm_test(a, b), "n_items": len(ids)}
      out["steps"][str(step)] = row
    res[split] = out
  pathlib.Path(args.out).write_text(json.dumps(res, indent=1))
  for split, r in res.items():
    print(f"\n== {split}  SFT {r['sft']['acc']:.3f} ({r['sft']['tokens']:.0f} tok)")
    for step, row in r["steps"].items():
      cells = [f"{a} {row[a]['acc_mean']:.3f}±{row[a]['acc_sd']} ({row[a]['tokens_mean']:.0f}) "
               f"vsSFT {row[a]['minus_sft_acc']:+.3f} {row[a]['seeds_above_sft']}/{len(row[a]['models'])}"
               for a in ("e2", "e3b") if a in row]
      d = row.get("e3b_minus_e2")
      print(f"  step {step:>3}: " + " | ".join(cells) +
            (f" | E3b-E2 {d['acc_seedmean']:+.3f} {d['paired_acc'][1:]} p={d['perm_p_one_sided']}" if d else ""))


if __name__ == "__main__":
  main()
