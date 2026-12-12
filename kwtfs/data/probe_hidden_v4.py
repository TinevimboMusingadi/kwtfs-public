"""v4 follow-up C: the 4B probe on Qwen3-4B hidden states instead of MiniLM embeddings.

select_v4 fits the cross-fitted mode-value probe on MiniLM sentence embeddings.
This rebuilds it on the feature v3 used (Qwen3-4B's final hidden state at the last
token of the auto prompt, kwtfs.mode_value.extract) over exactly the same items:
the 15,000 selected pool items (SFT + RL) train the probe, the RL items get
cross-fitted utilities (5 folds, seed 0, same fold assignment as select_v4), and
the val_v4 items measure router quality.

    # 1. items to extract (feature order of select_v4; extraction order is irrelevant)
    python -m kwtfs.data.probe_hidden_v4 items --write runs/probeC/items.jsonl
    # 2. TPU: python -m kwtfs.mode_value extract --items in/items.jsonl --model qwen3-4b=Qwen/Qwen3-4B
    # 3. CPU: probe quality (MiniLM vs hidden) and the annotated RL file
    python -m kwtfs.data.probe_hidden_v4 fit --hidden runs/probeC/hidden.npz \
        --write data/kwtfs/v4/train/rl_4B_hidden.jsonl --report docs/data/v4_probe_hidden_4b.json
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from kwtfs import mode_value
from kwtfs.data import schema, select_v4

SIZE = "4B"


def feature_ids(items: dict, pool_path, profiles_dir) -> tuple[list[str], int]:
  """select_v4's feat_ids: sorted(chosen) + sorted(val_v4 items profiled at every size)."""
  chosen = [json.loads(line)["id"] for line in open(pool_path, encoding="utf-8")]
  val = [i for i, it in items.items() if it.split == "val_v4"]
  prof_dir = pathlib.Path(profiles_dir)
  have = None
  for s in select_v4.SIZES:
    ids = set()
    with open(prof_dir / f"{s}.jsonl", encoding="utf-8") as fh:
      for line in fh:
        ids.add(json.loads(line)["id"])
    have = ids if have is None else have & ids
  return sorted(chosen) + sorted(i for i in val if i in have), len(chosen)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("cmd", choices=["items", "fit"])
  ap.add_argument("--items", default="data/kwtfs/v4/full_ladder.jsonl")
  ap.add_argument("--pool", default="data/kwtfs/v4/train/train_pool.jsonl")
  ap.add_argument("--profiles", default="runs/full-v4")
  ap.add_argument("--rl", default="data/kwtfs/v4/train/rl_4B.jsonl")
  ap.add_argument("--embed-cache", default="data/kwtfs/v4/embeddings_cache.npz")
  ap.add_argument("--hidden")
  ap.add_argument("--write", required=True)
  ap.add_argument("--report")
  args = ap.parse_args()

  items = {it.id: it for it in schema.read(args.items)}
  feat_ids, n_train = feature_ids(items, args.pool, args.profiles)
  if args.cmd == "items":
    sel = sorted((items[i] for i in feat_ids), key=lambda it: len(it.question) + sum(
        len(o) for o in (it.options or [])))  # similar lengths share a batch
    pathlib.Path(args.write).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.write).write_text("".join(it.to_json() + "\n" for it in sel), encoding="utf-8")
    print(f"[probe_hidden_v4] {len(sel)} items ({n_train} train, {len(sel) - n_train} val_v4)"
          f" -> {args.write}")
    return

  prof = select_v4.load_profiles(pathlib.Path(args.profiles) / f"{SIZE}.jsonl")
  train_idx = set(range(n_train))
  val_idx = set(range(n_train, len(feat_ids)))
  with open(args.rl, encoding="utf-8") as fh:
    rows = [json.loads(line) for line in fh if line.strip()]
  rl_ids = {r["id"] for r in rows}

  z = np.load(args.hidden)
  pos = {str(x): k for k, x in enumerate(z["ids"])}
  missing = [i for i in feat_ids if i not in pos]
  if missing:
    raise SystemExit(f"hidden.npz lacks {len(missing)} feature items, e.g. {missing[:3]}")
  H = z["H"][[pos[i] for i in feat_ids]].astype(np.float32)

  from kwtfs.data import semantic  # pylint: disable=g-import-not-at-top
  from kwtfs.data.loaders_v4 import dedup_text  # pylint: disable=g-import-not-at-top

  def no_model(texts):
    raise SystemExit(f"{len(texts)} texts are not in the MiniLM cache")

  E = semantic.CachedEmbedder(no_model, args.embed_cache)(
      [dedup_text(items[i]) for i in feat_ids]).astype(np.float32)

  report = {"size": SIZE, "n_train": n_train, "n_val_v4": len(val_idx), "rl_rows": len(rows),
            "hidden_dim": int(H.shape[1])}
  util = {}
  for name, F in (("minilm", E), ("hidden", H)):
    model = mode_value.fit(F, feat_ids, prof, train_idx)
    rep = mode_value.evaluate(model, F, feat_ids, prof, val_idx, items)
    rep.pop("probe_mode_share", None)
    report[name] = rep
    util[name] = mode_value.annotate(F, feat_ids, prof, train_idx, rl_ids)
    print(f"[probe_hidden_v4] {name}: {json.dumps(rep['router_utility'])}", flush=True)

  # the MiniLM branch must reproduce the utilities already in rl_4B.jsonl
  diffs = [abs(r["utilities"][m] - util["minilm"][r["id"]][m]) for r in rows
           for m in r.get("utilities", {})]
  report["minilm_reproduces_rl_file_max_abs_diff"] = round(float(max(diffs)), 6) if diffs else None
  # how different the two reward signals are on the RL prompts
  modes = mode_value.MODES
  pick = {k: [max(u[i], key=u[i].get) for i in sorted(rl_ids)] for k, u in util.items()}
  report["rl_argmax_agreement"] = round(float(np.mean(
      [a == b for a, b in zip(pick["minilm"], pick["hidden"])])), 4)
  report["rl_argmax_share"] = {k: {m: round(v.count(m) / len(v), 4) for m in modes}
                               for k, v in pick.items()}
  report["rl_corr_per_mode"] = {m: round(float(np.corrcoef(
      [util["minilm"][i][m] for i in sorted(rl_ids) if m in util["hidden"][i]],
      [util["hidden"][i][m] for i in sorted(rl_ids) if m in util["hidden"][i]])[0, 1]), 4)
      for m in modes}

  with open(args.write, "w", encoding="utf-8") as fh:
    for r in rows:
      r["utilities"] = util["hidden"][r["id"]]
      fh.write(json.dumps(r, ensure_ascii=False) + "\n")
  print(f"[probe_hidden_v4] {len(rows)} rows -> {args.write}")
  if args.report:
    pathlib.Path(args.report).write_text(json.dumps(report, indent=1))
  print(json.dumps({k: v for k, v in report.items() if k not in ("minilm", "hidden")}, indent=1))


if __name__ == "__main__":
  main()
