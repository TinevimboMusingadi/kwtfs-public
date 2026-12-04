"""Apply the B7 audit to the v4 split files (docs/v4-data-plan.md, section 7.3).

    python -m kwtfs.data.apply_audit_v4

Inputs:
- data/kwtfs/v4/audit/gemini_flags_all_hydrogen.jsonl: solve + re-check for every
  non-procedural item;
- data/kwtfs/v4/audit/adjudicated.jsonl: the third call on queued items
  (KEY / SOLVER / BOTH / NEITHER);
- docs/data/audit_decisions_v4_pilot.json: hand triage of the pilot queue, which
  overrides the model verdicts for those items.

Policy (set on the hand checks recorded in docs/data/audit_v4.md):
- bev-decision: labels record real outcomes, so flags stand (kept, as in v3);
- KEY verdict: kept;
- SOLVER, BOTH or NEITHER: dropped. The "item is suspect" call held on 28 of 30
  hand-checked SOLVER verdicts, but the solver's own answer was clearly right in
  only about 7 of them, so no key is rewritten from a model answer;
- hand-triaged items: the hand decision (fix, drop or keep) applies.

Writes the split files in place (dropped items removed, fixed items carry
meta.gold_before_audit), docs/data/audit_decisions_v4.json (every queued item with
its action and reason) and docs/data/audit_v4_report.json (per-source rates with
Wilson intervals), then refreshes MANIFEST.sha256.
"""

from __future__ import annotations

import collections
import json
import math

from kwtfs.data import build_v4, schema, sources

V4 = sources.ROOT / "data" / "kwtfs" / "v4"
AUDIT = V4 / "audit"
DOCS = sources.ROOT / "docs" / "data"
SPLITS = ("pool", "test_v4", "val_v4", "ood_v4")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
  if n == 0:
    return (0.0, 0.0)
  p = k / n
  d = 1 + z * z / n
  c = (p + z * z / (2 * n)) / d
  h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))


def decide(flags: dict, adjudicated: dict, hand: dict) -> dict:
  """{id: {"action": keep|drop|fix, "gold": new gold or None, "why": ...}} for queued items."""
  out = {}
  for i, f in flags.items():
    hand_item = i in hand["fix_gold"] or i in hand["drop"] or i in hand["keep"]
    if not f.get("queued") and not hand_item:  # hand decisions apply even when not queued
      continue
    if i in hand["fix_gold"]:
      out[i] = {"action": "fix", "gold": hand["fix_gold"][i]["gold"],
                "why": "hand: " + hand["fix_gold"][i]["reason"]}
    elif i in hand["drop"]:
      out[i] = {"action": "drop", "gold": None, "why": "hand: " + hand["drop"][i]}
    elif i in hand["keep"]:
      out[i] = {"action": "keep", "gold": None, "why": "hand: " + hand["keep"][i]}
    elif f["source"] == "bev-decision":
      out[i] = {"action": "keep", "gold": None, "why": "outcome label; flags stand (as in v3)"}
    else:
      a = adjudicated.get(i, {})
      v = a.get("verdict")
      if v == "KEY":
        out[i] = {"action": "keep", "gold": None, "why": f"adjudicated KEY: {a.get('verdict_reason')}"}
      else:
        out[i] = {"action": "drop", "gold": None,
                  "why": f"adjudicated {v}: {a.get('verdict_reason')}"}
  return out


def main() -> None:
  flags = {json.loads(l)["id"]: json.loads(l)
           for l in open(AUDIT / "gemini_flags_all_hydrogen.jsonl", encoding="utf-8")}
  adjudicated = {json.loads(l)["id"]: json.loads(l)
                 for l in open(AUDIT / "adjudicated.jsonl", encoding="utf-8")}
  hand = json.loads((DOCS / "audit_decisions_v4_pilot.json").read_text(encoding="utf-8"))
  dec = decide(flags, adjudicated, hand)

  per_source = collections.defaultdict(collections.Counter)
  for i, f in flags.items():
    per_source[f["source"]]["audited"] += 1
    if i in dec:
      per_source[f["source"]][dec[i]["action"]] += 1
      per_source[f["source"]]["queued"] += 1

  files = {}
  for s in SPLITS:
    kept = []
    rows = schema.read(V4 / f"{s}.jsonl")
    if any("audit" in it.meta for it in rows):
      raise SystemExit(f"{s}.jsonl is already audited; restore the pre-audit files first")
    for it in rows:
      d = dec.get(it.id)
      if d and d["action"] == "drop":
        continue
      if d and d["action"] == "fix":
        it.meta["gold_before_audit"] = it.gold
        it.gold = d["gold"]
      if it.id in flags:
        it.meta["audit"] = {"model": "gemini-4-hydrogen",
                            "action": d["action"] if d else "agreed"}
      kept.append(it)
    schema.write(V4 / f"{s}.jsonl", kept)
    files[s] = len(kept)

  names = [f"{s}.jsonl" for s in SPLITS] + [f"v3_{s}.jsonl" for s in ("test", "val", "ood", "ood_hard")]
  manifest = {n: build_v4.sha256(V4 / n) for n in names}
  (V4 / "MANIFEST.sha256").write_text("".join(f"{h}  {n}\n" for n, h in sorted(manifest.items())))

  report = {"policy": __doc__.split("Policy")[1].split("Writes")[0].strip(),
            "rows_after_audit": files, "total_after_audit": sum(files.values()),
            "actions": dict(collections.Counter(d["action"] for d in dec.values())),
            "by_source": {}, "manifest": manifest}
  for src, c in sorted(per_source.items()):
    bad = c["drop"] + c["fix"]
    report["by_source"][src] = {**dict(c), "estimated_error_rate": round(bad / c["audited"], 4),
                                "wilson_95": wilson(bad, c["audited"])}
  (DOCS / "audit_v4_report.json").write_text(json.dumps(report, indent=1))
  (DOCS / "audit_decisions_v4.json").write_text(json.dumps({
      "reviewer": "gemini-4-hydrogen (solve, re-check, adjudicate) with Claude's hand triage of "
                  "the pilot queue and a 30-item hand check of SOLVER verdicts; human "
                  "spot-check of 100 decisions pending",
      "decisions": dec}, indent=1, ensure_ascii=False))
  print(json.dumps({k: report[k] for k in ("rows_after_audit", "total_after_audit", "actions")}, indent=1))
  for src, r in report["by_source"].items():
    print(f"{src:14s} audited={r['audited']:5d} drop={r.get('drop', 0):4d} fix={r.get('fix', 0):2d} "
          f"rate={r['estimated_error_rate']:.3f} {r['wilson_95']}")


if __name__ == "__main__":
  main()
