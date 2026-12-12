#!/usr/bin/env bash
# Compute ledger for the v4 runs started from this repo: TPU spot spend per run from the
# GCS markers each VM writes (scripts/spend.py), for the v4 orchestrator buckets. Only runs
# named v4-* (v4a-* / v4a2-* in the follow-up A buckets) are counted, so other sessions' TPU
# work is never included.
#
#   scripts/v4_compute.sh            prints per-run hours and USD, and a total per bucket
set -uo pipefail
cd "$(dirname "$0")/.."
G="env -u CLOUDSDK_AUTH_ACCESS_TOKEN gcloud"
for entry in tpu:v4- tpu8b:v4- eval:v4- eval8b:v4- evalA:v4a- evalA2:v4a2-; do
  bucket=gs://tpu-builder1-kwtfs/v4/${entry%%:*}; prefix=${entry#*:}
  w=$(mktemp -d); mkdir -p "$w/runs"
  $G storage rsync -r -q "$bucket/orchestrator/runs" "$w/runs" >/dev/null 2>&1
  touch "$w/runs/spend.csv"
  # runs launched from this machine instead of an orchestrator (e.g. the 4B SFT rerun)
  [ -f runs/spend.csv ] && tail -n +2 runs/spend.csv >> "$w/runs/spend.csv"
  [ -s "$w/runs/spend.csv" ] || { echo "$bucket: no runs yet"; continue; }
  grep -q '^run,' "$w/runs/spend.csv" || sed -i '1i run,type,zone,started_utc,max_hours,rate_usd_h,max_usd' "$w/runs/spend.csv"
  echo "== $bucket"
  (cd "$w" && KWTFS_BUCKET=$bucket CLOUDSDK_AUTH_ACCESS_TOKEN= python3 "$OLDPWD/scripts/spend.py" --prefix "$prefix" --ledger runs/spend.csv)
done
