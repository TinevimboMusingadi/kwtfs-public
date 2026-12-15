#!/usr/bin/env bash
# Compute ledger for the v4 runs started from this repo: TPU spot spend per run from the
# GCS markers each VM writes (scripts/spend.py), for the v4 orchestrator buckets. Only
# runs named v4-* (v4a-*, v4a2-*, v4c-*, v4r1-*, v4r1b-*, v4r2-*, v4r3-* in the follow-up buckets) are counted, so other sessions' TPU work is never included.
#
#   scripts/v4_compute.sh            prints per-run hours and USD, and a total per bucket
set -uo pipefail
cd "$(dirname "$0")/.."
G="env -u CLOUDSDK_AUTH_ACCESS_TOKEN gcloud"
V=gs://tpu-builder1-kwtfs/v4
# bucket[|ledger bucket|run prefix]: follow-up B kept one orchestrator ledger in tpu8b2 for its
# training runs (v4-rl-*) and for the eval it started in eval8b2 (v4-eval-*, preempted 8 times).
for entry in $V/tpu $V/tpu8b $V/eval $V/eval8b "$V/tpu8b2|$V/tpu8b2|v4-rl-" "$V/eval8b2|$V/tpu8b2|v4-eval-" $V/eval8b3 "$V/evalA||v4a-" "$V/evalA2||v4a2-" "$V/probeC||v4" "$V/r1|$V/r1/val_ledger|v4r1-val-" "$V/r1||v4r1-test-" "$V/r1b|$V/r1b/val_ledger|v4r1b-val-" "$V/r1b||v4r1b-test-" "$V/r3|$V/r3/train_ledger_all|v4r3-rl-" "$V/r3|$V/r3/val_ledger|v4r3-val-" "$V/r3||v4r3-test-" \
    "$V/r2|$V/r2/train_ledger|v4r2-" "$V/r2|$V/r2/stage2_ledger|v4r2-" "$V/r2|$V/r2/test_ledger|v4r2-" \
    "$V/r2|$V/r2/direct_ledger|v4r2-" "$V/r2||v4r2-" \
    "$V/r2b|$V/r2b/train_ledger|v4r2-" "$V/r2b|$V/r2b/val_ledger|v4r2-" "$V/r2b||v4r2-"; do
  IFS='|' read -r bucket ledger prefix <<< "$entry"; ledger=${ledger:-$bucket}; prefix=${prefix:-v4-}
  w=$(mktemp -d); mkdir -p "$w/runs"
  $G storage rsync -r -q "$ledger/orchestrator/runs" "$w/runs" >/dev/null 2>&1
  touch "$w/runs/spend.csv"
  # runs launched from this machine instead of an orchestrator (e.g. the 4B SFT rerun)
  [ -f runs/spend.csv ] && tail -n +2 runs/spend.csv >> "$w/runs/spend.csv"
  [ -s "$w/runs/spend.csv" ] || { echo "$bucket: no runs yet"; continue; }
  grep -q '^run,' "$w/runs/spend.csv" || sed -i '1i run,type,zone,started_utc,max_hours,rate_usd_h,max_usd' "$w/runs/spend.csv"
  echo "== $bucket"
  (cd "$w" && KWTFS_BUCKET=$bucket CLOUDSDK_AUTH_ACCESS_TOKEN= python3 "$OLDPWD/scripts/spend.py" --prefix "$prefix" --ledger runs/spend.csv)
done
# R1 (stopping step chosen on validation): v4/r1 (1.7B and 4B, orchestrator kwtfs-orch-r1, label v4r1,
# cap $12) and v4/r1b (8B, kwtfs-orch-r1b, label v4r1b, cap $18). Queues scripts/queues/v4_r1*.queue.
# The r1 test stage ran on a second orchestrator (kwtfs-orch-r1t, cap $8) after kwtfs-orch-r1 had gone; its
# ledger mirror would overwrite the val one, so the val ledger was copied to v4/r1/val_ledger first.
# Likewise the 8B test stage (kwtfs-orch-r1bt, cap $12 of the remaining r1b $18) after copying to v4/r1b/val_ledger.
# R3 (4B with a fast-heavy RL pool): v4/r3, label v4r3, one orchestrator at a time, $22 in all on the
# watchdog estimate. Training ran on kwtfs-orch-r3 ($10.5 cap, reached) and kwtfs-orch-r3b; the second
# overwrote the first's mirror, so the two were merged into v4/r3/train_ledger_all (spend.csv rows of both,
# preempted segments of both). Validation (kwtfs-orch-r3v) ledger copied to v4/r3/val_ledger; test
# (kwtfs-orch-r3t) reads the live mirror. The 4B profiling of the new generator items ran on one spot L4
# (scripts/gpu_profile_vm.sh, run r3-4b in v4/r3/v4/profiles), not counted here.
# R2 (steps before 25): v4/r2 (1.7B and 4B, label v4r2, cap $21 after a raise from $17) and v4/r2b (8B, label
# v4r2b). One orchestrator per bucket at a time; a new one overwrites <bucket>/orchestrator/runs, so the previous
# ledger is copied first. v4/r2: kwtfs-orch-r2 (training; hit its $12 watchdog cap with 10 of 12 runs done) ->
# train_ledger, whose spend.csv drops the two unfinished runs (full copy: spend_full.csv); kwtfs-orch-r2s2 (those two
# runs, from step 0, plus validation of the ten finished runs) -> stage2_ledger, with the two runs' earlier preempted
# segments added to their segments.csv; kwtfs-orch-r2t (seed-2 E2 validation and test) -> test_ledger; one test job
# launched from the working machine -> direct_ledger; kwtfs-orch-r2t3 (the test adapters left when the working machine
# restarted) is read live. Two test runs in test_ledger/direct_ledger lost their VMs without writing logs/REASON, so
# spend.py times them to "now" and overstates them; docs/v4-compute.md uses their last log upload (00:20 UTC) instead.
# v4/r2b: kwtfs-orch-r2b (training) -> train_ledger; kwtfs-orch-r2bv (validation) -> val_ledger; kwtfs-orch-r2bt (test) read live.
