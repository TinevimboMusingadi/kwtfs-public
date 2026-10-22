#!/usr/bin/env bash
# Keep a spot run going through preemptions, with a hard bound on relaunches.
#
#   scripts/run_until_done.sh <run> <type> <rate_usd_h> <max_hours> <module> -- <module args...>
#
# Each attempt is scripts/launch_any.sh (zone search + heartbeat). When the VM is
# gone, the run is finished if logs/REASON exists; otherwise it was preempted: any
# VM left in PREEMPTED state is deleted, the stale logs/GUARD_OK is removed (so the
# next launch waits for the new VM's own self-delete gate), and the run is relaunched
# with RESUME=1 so it continues from its checkpoint in GCS. At most MAX_ATTEMPTS
# (default 6) attempts. This script's PID is written to runs/<run>/supervisor.pid;
# kill it (and its launch_any/tpu.sh children) to stop.
set -uo pipefail
cd "$(dirname "$0")/.."
run=$1; shift
: "${KWTFS_PROJECT:?}" "${KWTFS_BUCKET:?}"
gcs="${KWTFS_BUCKET%/}/$run"
mkdir -p "runs/$run"
echo $$ > "runs/$run/supervisor.pid"
if gcloud storage cat "$gcs/logs/REASON" >/dev/null 2>&1; then  # idempotent: a finished run is skipped
  echo "[$run] already finished: $(gcloud storage cat "$gcs/logs/REASON")"; exit 0
fi
# A GUARD_OK left by an earlier VM that is no longer running would let the next launch
# skip waiting for the new VM's own self-delete gate: record its segment and remove it.
zone0=$(cat "runs/$run/zone" 2>/dev/null || echo "")
if gcloud storage ls "$gcs/logs/GUARD_OK" >/dev/null 2>&1 && { [ -z "$zone0" ] || \
   ! gcloud compute tpus tpu-vm describe "kwtfs-$run" --zone="$zone0" --project="$KWTFS_PROJECT" \
       --format='value(state)' 2>/dev/null | grep -qE "READY|CREATING"; }; then
  started=$(gcloud storage ls -l "$gcs/logs/GUARD_OK" 2>/dev/null | awk 'NR==1{print $2}')
  last=$(gcloud storage ls -l "$gcs/logs/job.log" 2>/dev/null | awk 'NR==1{print $2}')
  [ -n "$started" ] && echo "$started,${last:-$started}" >> "runs/$run/segments.csv"
  gcloud storage rm "$gcs/logs/GUARD_OK" >/dev/null 2>&1 || true
fi
for attempt in $(seq 1 "${MAX_ATTEMPTS:-6}"); do
  echo "[$run] attempt $attempt at $(date -u +%H:%M)"
  if [ "$attempt" -gt 1 ] || gcloud storage ls "$gcs/logs/" >/dev/null 2>&1; then
    export RESUME=1
  fi
  bash scripts/launch_any.sh "$run" "$@"
  rc=$?
  if gcloud storage cat "$gcs/logs/REASON" >/dev/null 2>&1; then
    echo "[$run] finished: $(gcloud storage cat "$gcs/logs/REASON")"; exit 0
  fi
  [ $rc = 3 ] && { echo "[$run] launcher refused (rc 3); stopping"; exit 3; }
  zone=$(cat "runs/$run/zone" 2>/dev/null || echo "")
  if [ -n "$zone" ]; then
    state=$(gcloud compute tpus tpu-vm describe "kwtfs-$run" --zone="$zone" --project="$KWTFS_PROJECT" \
            --format='value(state)' 2>/dev/null || echo GONE)
    echo "[$run] no REASON; VM state in $zone: ${state:-GONE} (preempted)"
    [ "$state" = PREEMPTED ] && gcloud compute tpus tpu-vm delete "kwtfs-$run" --zone="$zone" \
        --project="$KWTFS_PROJECT" --quiet >/dev/null 2>&1
  fi
  # keep this segment's VM time for scripts/spend.py before the marker goes
  started=$(gcloud storage ls -l "$gcs/logs/GUARD_OK" 2>/dev/null | awk 'NR==1{print $2}')
  [ -n "$started" ] && echo "$started,$(date -u +%FT%TZ)" >> "runs/$run/segments.csv"
  gcloud storage rm "$gcs/logs/GUARD_OK" >/dev/null 2>&1 || true
  sleep 60
done
echo "[$run] gave up after ${MAX_ATTEMPTS:-6} attempts"; exit 1
