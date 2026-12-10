"""P1 pilot report (docs/v4-data-plan.md, 12.2): runs/v4_pilot.json.

    python -m kwtfs.data.pilot_report --profiles runs/v4-pilot --items data/kwtfs/v4/pilot_800.jsonl \
        --seconds 0.6B=129 1.7B=201 4B=374 8B=630 --usd-per-hour 0.30 --full-items 40504

Per size: accuracy and mean tokens per mode, the top-up share, labels at
lambda = 0.0005 (label = argmax U, ties to the cheaper mode), the label classes
of plan section 2 (ambiguous: margin < 0.05), flips across sizes, measured
throughput, and the full-run time and cost extrapolated from it.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib

from kwtfs.data import schema
from kwtfs.data.profile_vllm import LAMBDA

ORDER = {"jev": 0, "direct": 1, "cot": 2}
AMBIGUOUS = 0.05


def load(path) -> dict[str, dict[str, dict]]:
  out = collections.defaultdict(dict)
  for line in open(path, encoding="utf-8"):
    r = json.loads(line)
    out[r["id"]][r["mode"]] = r  # later rows (top-ups) replace earlier ones
  return out


def utilities(modes: dict[str, dict], lam: float = LAMBDA) -> dict[str, float]:
  u = {}
  for m, r in modes.items():
    if m == "jev":
      u[m] = r["p_gold"] - lam
    else:
      u[m] = sum(r["correct"]) / len(r["correct"]) - lam * sum(r["tokens"]) / len(r["tokens"])
  return u


def label(u: dict[str, float]) -> tuple[str, float]:
  best = max(u, key=lambda m: (u[m], -ORDER[m]))
  rest = [v for m, v in u.items() if m != best]
  return best, (u[best] - max(rest)) if rest else 1.0


def size_report(rows, items_by_id) -> dict:
  acc, tok = collections.defaultdict(list), collections.defaultdict(list)
  labels, classes, by_source = {}, collections.Counter(), collections.defaultdict(collections.Counter)
  topped = 0
  for i, modes in rows.items():
    for m, r in modes.items():
      acc[m].append(sum(r["correct"]) / len(r["correct"]))
      tok[m].append(sum(r["tokens"]) / len(r["tokens"]))
    topped += any(r.get("topped_up") for r in modes.values())
    best, margin = label(utilities(modes))
    labels[i] = (best, margin)
    cls = "ambiguous" if margin < AMBIGUOUS else ("cot-clear" if best == "cot" else "fast-clear")
    classes[cls] += 1
    by_source[items_by_id[i].source if i in items_by_id else "?"][cls] += 1
  n = len(rows)
  return {
      "items": n,
      "accuracy": {m: round(sum(v) / len(v), 4) for m, v in acc.items()},
      "mean_tokens": {m: round(sum(v) / len(v), 1) for m, v in tok.items()},
      "label_share": {m: round(sum(1 for b, _ in labels.values() if b == m) / n, 3)
                      for m in ("jev", "direct", "cot")},
      "class_share": {k: round(v / n, 3) for k, v in sorted(classes.items())},
      "topped_up_share": round(topped / n, 3),
      "by_source": {s: dict(c) for s, c in sorted(by_source.items())},
  }, labels


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--profiles", required=True, help="folder with <size>.jsonl")
  ap.add_argument("--items", required=True)
  ap.add_argument("--sizes", nargs="+", default=["0.6B", "1.7B", "4B", "8B"])
  ap.add_argument("--seconds", nargs="+", default=[], help="size=seconds of profiling wall time")
  ap.add_argument("--usd-per-hour", type=float, default=0.30)
  ap.add_argument("--full-items", type=int, default=40504)
  ap.add_argument("--out", default="runs/v4_pilot.json")
  args = ap.parse_args()
  items = {it.id: it for it in schema.read(args.items)}
  secs = dict(s.split("=") for s in args.seconds)
  report, all_labels = {"lambda": LAMBDA, "ambiguous_margin": AMBIGUOUS, "sizes": {}}, {}
  for size in args.sizes:
    rows = load(pathlib.Path(args.profiles) / f"{size}.jsonl")
    rep, labels = size_report(rows, items)
    if size in secs:
      rate = rep["items"] / float(secs[size])
      hours = args.full_items / rate / 3600
      rep["items_per_second"] = round(rate, 2)
      rep["full_run_hours"] = round(hours, 2)
      rep["full_run_usd"] = round(hours * args.usd_per_hour, 2)
    report["sizes"][size] = rep
    all_labels[size] = labels
  common = set.intersection(*(set(v) for v in all_labels.values()))
  flips = [i for i in common if len({all_labels[s][i][0] for s in args.sizes}) > 1]
  clear_flips = [i for i in flips if sum(all_labels[s][i][1] >= AMBIGUOUS for s in args.sizes) >= 2
                 and len({all_labels[s][i][0] for s in args.sizes
                          if all_labels[s][i][1] >= AMBIGUOUS}) > 1]
  report["flips"] = {"items": len(common), "any_label_change": round(len(flips) / len(common), 3),
                     "clear_change": round(len(clear_flips) / len(common), 3)}
  if all("full_run_hours" in report["sizes"][s] for s in args.sizes):
    report["full_run"] = {
        "items": args.full_items,
        "hours_one_gpu": round(sum(report["sizes"][s]["full_run_hours"] for s in args.sizes), 1),
        "usd": round(sum(report["sizes"][s]["full_run_usd"] for s in args.sizes), 2),
        "usd_per_hour_assumed": args.usd_per_hour}
  pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  pathlib.Path(args.out).write_text(json.dumps(report, indent=1))
  print(json.dumps({k: v for k, v in report.items() if k != "sizes"}, indent=1))
  for s in args.sizes:
    r = report["sizes"][s]
    print(s, {k: r[k] for k in ("accuracy", "mean_tokens", "label_share", "class_share",
                                "topped_up_share") if k in r},
          {k: r.get(k) for k in ("items_per_second", "full_run_hours", "full_run_usd")})


if __name__ == "__main__":
  main()
