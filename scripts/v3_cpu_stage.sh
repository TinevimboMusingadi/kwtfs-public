#!/usr/bin/env bash
# v3 CPU steps between profiling/prep (TPU) and SFT/RL (TPU), for one model.
#
#   scripts/v3_cpu_stage.sh <tag> <profile_run> <prep_run> [rl_ids.jsonl]
#   e.g. scripts/v3_cpu_stage.sh 8b v3-profile-8b v3-prep-8b data/kwtfs/rl.jsonl
#
# Reads runs/<profile_run>/profile.jsonl and runs/<prep_run>/{hidden.npz,traces.jsonl}
# (scripts/tpu.sh fetch puts them there) and writes, under data/kwtfs/:
#   labelled_<tag>.jsonl   every item with the labels measured on this model
#   labels_<tag>.json      the label-quality gates (stability, headroom, ...)
#   rl_<tag>.jsonl         RL prompts: the same item ids as rl_ids (v2's <=448-token
#                          RL file, so every scale trains on identical prompts), with
#                          this model's labels and cross-fitted probe utilities
#   sft_<tag>.jsonl        obedience + routing SFT examples (self-distilled CoT)
#   runs/mode_value_<tag>/ probe + report
set -euo pipefail
cd "$(dirname "$0")/.."
tag=$1; prof=runs/$2/profile.jsonl; prep=runs/$3; ids=${4:-data/kwtfs/rl.jsonl}
items=data/kwtfs/items_v3.jsonl
python -m kwtfs.data.labels --items "$items" --profile "$prof" --report > "data/kwtfs/labels_$tag.json"
python -m kwtfs.data.labels --items "$items" --profile "$prof" --write "data/kwtfs/labelled_$tag.jsonl"
python -m kwtfs.mode_value train --items "$items" --hidden "$prep/hidden.npz" --profile "$prof" \
  --out "runs/mode_value_$tag"
python - "$ids" "data/kwtfs/labelled_$tag.jsonl" "data/kwtfs/rl_${tag}_raw.jsonl" <<'EOF'
import json, sys
keep = {json.loads(l)["id"] for l in open(sys.argv[1], encoding="utf-8")}
rows = [l for l in open(sys.argv[2], encoding="utf-8") if json.loads(l)["id"] in keep]
open(sys.argv[3], "w", encoding="utf-8").writelines(rows)
print(f"rl: {len(rows)} of {len(keep)} ids have labels on this model")
EOF
python -m kwtfs.mode_value annotate --items "$items" --hidden "$prep/hidden.npz" --profile "$prof" \
  --rl "data/kwtfs/rl_${tag}_raw.jsonl" --write "data/kwtfs/rl_$tag.jsonl"
python -m kwtfs.data.sft_data --items "$items" --profile "$prof" --traces "$prep/traces.jsonl" \
  --out "data/kwtfs/sft_$tag.jsonl"
wc -l data/kwtfs/*_"$tag".jsonl
