"""Equivalence check before the full v4 run (docs/v4-data-plan.md, 8.2).

    python -m kwtfs.data.equivalence --v3 runs/v3/profile.jsonl --v4 runs/v4-profile/8b/profile.jsonl

Compares a new (vLLM) profile with the stored v3 profile on the items both hold:
- jev: argmax letter agreement must be at least 99%;
- direct and cot: accuracy must agree within sampling error (a two-proportion z
  test on all samples, |z| < 2.58), checked per mode;
- tokens: mean generated tokens within 5% per mode.
The direct cap moved from 32 (v3 profile) to 48 (shared with eval), so direct
token counts are compared only on completions shorter than 32 tokens in both.
"""

from __future__ import annotations

import argparse
import json
import math


def load(path):
  rows = {}
  for line in open(path, encoding="utf-8"):
    r = json.loads(line)
    if r["mode"] in ("jev", "direct", "cot"):
      rows[(r["id"], r["mode"])] = r
  return rows


def compare(v3: dict, v4: dict) -> dict:
  keys = sorted(set(v3) & set(v4))
  out = {"items": len({k[0] for k in keys})}
  jev = [k for k in keys if k[1] == "jev"]
  if jev:
    agree = sum(v3[k]["answers"][0] == v4[k]["answers"][0] for k in jev) / len(jev)
    out["jev"] = {"n": len(jev), "letter_agreement": round(agree, 4), "pass": agree >= 0.99}
  for mode in ("direct", "cot"):
    ks = [k for k in keys if k[1] == mode]
    if not ks:
      continue
    a = [c for k in ks for c in v3[k]["correct"]]
    b = [c for k in ks for c in v4[k]["correct"]]
    pa, pb = sum(a) / len(a), sum(b) / len(b)
    pool = (sum(a) + sum(b)) / (len(a) + len(b))
    se = math.sqrt(max(1e-12, pool * (1 - pool) * (1 / len(a) + 1 / len(b))))
    z = (pb - pa) / se
    if mode == "direct":
      ta = [t for k in ks for t in v3[k]["tokens"] if t < 32]
      tb = [t for k in ks for t in v4[k]["tokens"] if t < 32]
    else:
      ta = [t for k in ks for t in v3[k]["tokens"]]
      tb = [t for k in ks for t in v4[k]["tokens"]]
    ma, mb = sum(ta) / max(1, len(ta)), sum(tb) / max(1, len(tb))
    rel = abs(mb - ma) / max(1e-9, ma)
    out[mode] = {"n_items": len(ks), "acc_v3": round(pa, 4), "acc_v4": round(pb, 4),
                 "z": round(z, 2), "acc_pass": abs(z) < 2.58,
                 "tokens_v3": round(ma, 1), "tokens_v4": round(mb, 1),
                 "tokens_rel_diff": round(rel, 4), "tokens_pass": rel <= 0.05}
  out["pass"] = all(v.get("pass", True) and v.get("acc_pass", True) and v.get("tokens_pass", True)
                    for v in out.values() if isinstance(v, dict))
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--v3", required=True)
  ap.add_argument("--v4", required=True)
  args = ap.parse_args()
  print(json.dumps(compare(load(args.v3), load(args.v4)), indent=1))


if __name__ == "__main__":
  main()
