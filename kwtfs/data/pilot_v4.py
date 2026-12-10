"""The P1 pilot item set (docs/v4-data-plan.md, 12.2 and 8.2).

    python -m kwtfs.data.pilot_v4      # writes data/kwtfs/v4/pilot_800.jsonl

- 300 frozen v3 items (v3 test and val, spread over the six v3 genres): the
  equivalence check compares their new profile with the stored v3 profile;
- 500 v4 items spread evenly over every source and generator, from all four v4
  split files: they measure throughput, tokens per mode and the top-up share.
"""

from __future__ import annotations

import collections
import random

from kwtfs.data import schema, sources

V4 = sources.ROOT / "data" / "kwtfs" / "v4"


def spread(items, n, key, seed):
  by = collections.defaultdict(list)
  for it in items:
    by[key(it)].append(it)
  rng = random.Random(seed)
  for v in by.values():
    rng.shuffle(v)
  out, i, keys = [], 0, sorted(by)
  while len(out) < n and any(i < len(by[k]) for k in keys):
    for k in keys:
      if i < len(by[k]) and len(out) < n:
        out.append(by[k][i])
    i += 1
  return out


def main() -> None:
  v3 = schema.read(V4 / "v3_test.jsonl") + schema.read(V4 / "v3_val.jsonl")
  v4 = [it for s in ("pool", "test_v4", "val_v4", "ood_v4") for it in schema.read(V4 / f"{s}.jsonl")]
  pick = spread(v3, 300, lambda it: it.genre, 0) + spread(v4, 500, lambda it: it.source, 1)
  schema.write(V4 / "pilot_800.jsonl", pick)
  print(len(pick), collections.Counter(it.split for it in pick))


if __name__ == "__main__":
  main()
