"""Actual spot spend per run, from the GCS markers each VM writes.

    python scripts/spend.py [--prefix v3-]

A run's VM time is approximated as GUARD_OK (written once the VM is up) to
REASON (written just before it deletes itself), plus ~3 min for boot and
teardown; runs still going are timed to now. Rates are spot USD per chip-hour
from the Cloud Billing catalog (2026-10). The accelerator type comes from
runs/spend.csv, which `tpu.sh launch` appends to.
"""

import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import json
import os
import pathlib
import subprocess

PER_CHIP = {"v5litepod": 0.359, "v6e": 0.584}
OVERHEAD_H = 3 / 60


def chips(tpu_type: str) -> tuple[float, int]:
  family, n = tpu_type.rsplit("-", 1)
  return PER_CHIP[family], int(n)


def stat_time(uri: str):
  out = subprocess.run(["gcloud", "storage", "ls", "-j", uri], capture_output=True, text=True,
                       shell=os.name == "nt")
  if out.returncode:
    return None
  meta = json.loads(out.stdout)[0]["metadata"]
  return dt.datetime.fromisoformat(meta["timeCreated"].replace("Z", "+00:00"))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--prefix", default="v3-")
  ap.add_argument("--ledger", default="runs/spend.csv")
  args = ap.parse_args()
  bucket = os.environ["KWTFS_BUCKET"].rstrip("/")
  types = {}
  with open(args.ledger, encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
      types[row["run"]] = row["type"]  # last launch wins
  now = dt.datetime.now(dt.timezone.utc)
  runs = sorted(r for r in types if r.startswith(args.prefix))
  with cf.ThreadPoolExecutor(16) as pool:
    starts = list(pool.map(lambda r: stat_time(f"{bucket}/{r}/logs/GUARD_OK"), runs))
    ends = list(pool.map(lambda r: stat_time(f"{bucket}/{r}/logs/REASON"), runs))
  total = 0.0
  for run, start, end in zip(runs, starts, ends):
    if start is None and not (pathlib.Path("runs") / run / "segments.csv").exists():
      continue
    start = start or now
    hours = ((end or now) - start).total_seconds() / 3600 + OVERHEAD_H
    seg = pathlib.Path("runs") / run / "segments.csv"  # earlier, preempted segments
    if seg.exists():
      for line in seg.read_text().split():
        a, b = (dt.datetime.fromisoformat(x.replace("Z", "+00:00")) for x in line.split(","))
        hours += (b - a).total_seconds() / 3600 + OVERHEAD_H
    rate, n = chips(types[run])
    cost = hours * rate * n
    total += cost
    print(f"{run:28s} {types[run]:12s} {hours:5.2f} h  ${cost:6.2f}{'' if end else '  (running)'}")
  print(f"{'total':28s} {'':12s} {'':7s}  ${total:6.2f}")


if __name__ == "__main__":
  main()
