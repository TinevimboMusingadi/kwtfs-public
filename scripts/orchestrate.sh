#!/usr/bin/env bash
# Work through a queue of supervised TPU runs, a few at a time, from an always-on machine
# (the small GCE VM made by scripts/orchestrator_vm.sh, or any Linux box with gcloud).
#
#   scripts/orchestrate.sh <queue_file> [concurrency]
#
# Each non-empty, non-# line of the queue is one shell command, normally
#   VAR=... bash scripts/run_until_done.sh <run> <type> <rate> <hours> <module> -- <args>
# Lines run in order with at most <concurrency> (default 6) at once; a line starting
# with "WAIT" waits for every running job first (a barrier, e.g. before evaluation).
# runs/ (the spend ledger and preemption segments) and the per-job logs are mirrored
# to $KWTFS_BUCKET/orchestrator/ every few minutes. run_until_done.sh skips runs that
# already finished, so restarting the orchestrator is safe.
set -uo pipefail
cd "$(dirname "$0")/.."
: "${KWTFS_PROJECT:?}" "${KWTFS_BUCKET:?}"
queue=$1; conc=${2:-6}
mirror="${KWTFS_BUCKET%/}/orchestrator"
mkdir -p runs orch_logs
sync() { gcloud storage rsync -r runs "$mirror/runs" >/dev/null 2>&1; gcloud storage rsync -r orch_logs "$mirror/logs" >/dev/null 2>&1; }
( while true; do sync; sleep 240; done ) & syncer=$!
n=0
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in ''|'#'*) continue ;; esac
  if [ "${line%% *}" = WAIT ]; then
    echo "$(date -u +%FT%TZ) barrier: waiting for running jobs"
    # Never call a bare `wait`: with no job ids it would also wait for the syncer, forever.
    while [ -n "$(jobs -rp | grep -v "^$syncer$")" ]; do sleep 30; done
    continue
  fi
  while [ "$(jobs -rp | grep -vc "^$syncer$")" -ge "$conc" ]; do sleep 30; done
  n=$((n + 1))
  echo "$(date -u +%FT%TZ) start job $n: ${line:0:160}"
  bash -c "$line" > "orch_logs/job_$(printf %03d $n).log" 2>&1 &
  sleep 20
done < "$queue"
while [ -n "$(jobs -rp | grep -v "^$syncer$")" ]; do sleep 30; done
echo "$(date -u +%FT%TZ) queue finished"
kill $syncer 2>/dev/null; sync
