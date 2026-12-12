"""Labelled evaluation files for v4 training runs (input to kwtfs.eval.evaluate).

    python -m kwtfs.data.eval_v4 --size 4B --out data/kwtfs/v4/train/eval_4B.jsonl

Rows: every item of the frozen v3 sets (test, ood, ood_hard) and of test_v4, plus a
fixed sample of ood_v4 (OOD_V4_PER_SOURCE_SHARE of each held-out source, chosen by
hashed id, so every run and size is scored on the same rows), each with the label
measured on that size (kwtfs.data.labels.label, jev scored by the soft p_gold).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json

from kwtfs.data import labels, schema
from kwtfs.data.select_v4 import load_profiles

SPLITS = ("test", "ood", "ood_hard", "test_v4", "ood_v4")
OOD_V4_ROWS = 1200


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--size", required=True)
  ap.add_argument("--items", default="data/kwtfs/v4/full_ladder.jsonl")
  ap.add_argument("--profiles", default="runs/full-v4")
  ap.add_argument("--out", required=True)
  args = ap.parse_args()
  prof = load_profiles(f"{args.profiles}/{args.size}.jsonl")
  items = [it for it in schema.read(args.items) if it.split in SPLITS]
  by_src = collections.defaultdict(list)
  for it in items:
    if it.split == "ood_v4":
      by_src[it.source].append(it)
  n_ood = sum(len(v) for v in by_src.values())
  keep = set()
  for members in by_src.values():
    members.sort(key=lambda it: hashlib.sha1(it.id.encode()).hexdigest())
    keep.update(it.id for it in members[:round(OOD_V4_ROWS * len(members) / n_ood)])
  counts = collections.Counter()
  with open(args.out, "w", encoding="utf-8") as fh:
    for it in items:
      if it.split == "ood_v4" and it.id not in keep:
        continue
      rec = json.loads(it.to_json())
      rec["label"] = labels.label(labels.utilities(prof[it.id]))
      fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
      counts[it.split] += 1
  print(json.dumps(counts))


if __name__ == "__main__":
  main()
