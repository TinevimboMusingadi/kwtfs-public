"""R1: labelled validation files for choosing the GRPO stopping step, and their overlap check.

    python -m kwtfs.data.val_r1 --out data/kwtfs/v4/r1 --report docs/data/r1_val_overlap.json

Rows: every val_v4 item (543, cut from the deduplicated v4 pool by build_v4, stratified
by source) and every item of the frozen v3 val set (299, split "val"), each with the label
measured on that size, in the format of kwtfs.data.eval_v4 (the evaluator's labelled.jsonl).
One file per trained size: <out>/<size>/val_labelled.jsonl.

Overlap check, for each validation split against the training pool (train_pool.jsonl,
the SFT + RL items) and against every test split (test, ood, ood_hard, test_v4 and the
whole of ood_v4): shared ids, exact copies after normalisation, and near-copies with the
MinHash rule build_v4 used against the eval side (kwtfs.data.dedup.contaminated_mixed,
Jaccard >= 0.8 on question + options, plus the stem-only pass). Also within the
validation side (val_v4 against v3 val). Validation items that match the training pool or a
test split (shared id, exact or near copy) are left out of the files.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib

from kwtfs.data import dedup, labels, schema
from kwtfs.data.loaders_v4 import dedup_text
from kwtfs.data.select_v4 import TRAINED, load_profiles

VAL_SPLITS = ("val_v4", "val")
TEST_SPLITS = ("test", "ood", "ood_hard", "test_v4", "ood_v4")


def overlap(a: list, b: list) -> dict:
  ids = {it.id for it in a} & {it.id for it in b}
  hits = dedup.contaminated_mixed(a, b, key=dedup_text)
  exact = sum(j == 1.0 for _, j in hits.values())
  return {"n": len(a), "n_ref": len(b), "shared_ids": len(ids), "exact": exact,
          "near": len(hits) - exact, "hits": sorted(set(hits) | ids),
          "examples": sorted(hits.items())[:5]}


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--items", default="data/kwtfs/v4/full_ladder.jsonl")
  ap.add_argument("--pool", default="data/kwtfs/v4/train/train_pool.jsonl")
  ap.add_argument("--profiles", default="runs/full-v4")
  ap.add_argument("--out", required=True)
  ap.add_argument("--report", required=True)
  args = ap.parse_args()
  items = schema.read(args.items)
  by = collections.defaultdict(list)
  for it in items:
    by[it.split].append(it)
  train = schema.read(args.pool)
  rep = {"rule": "dedup.contaminated_mixed, Jaccard >= %.2f, key loaders_v4.dedup_text"
                 % dedup.THRESHOLD, "overlap": {}}
  for v in VAL_SPLITS:
    rep["overlap"][v] = {"train_pool": overlap(by[v], train)}
    for t in TEST_SPLITS:
      rep["overlap"][v][t] = overlap(by[v], by[t])
  drop = sorted({i for d in rep["overlap"].values() for r in d.values() for i in r["hits"]})
  rep["dropped"] = drop
  rep["overlap"]["val_v4"]["val"] = overlap(by["val_v4"], by["val"])
  print(json.dumps({v: {k: (r["shared_ids"], r["exact"], r["near"]) for k, r in d.items()}
                    for v, d in rep["overlap"].items()}, indent=1))
  rep["files"] = {}
  for size in TRAINED:
    prof = load_profiles(f"{args.profiles}/{size}.jsonl")
    dest = pathlib.Path(args.out) / size / "val_labelled.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    counts = collections.Counter()
    with open(dest, "w", encoding="utf-8") as fh:
      for it in items:
        if it.split not in VAL_SPLITS or it.id in drop:
          continue
        rec = json.loads(it.to_json())
        rec["label"] = labels.label(labels.utilities(prof[it.id])) if it.id in prof else None
        counts[it.split if it.id in prof else it.split + "_unprofiled"] += 1
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    rep["files"][size] = dict(counts)
    print(size, dict(counts), dest)
  pathlib.Path(args.report).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
  main()
