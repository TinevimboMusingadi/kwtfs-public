#!/usr/bin/env bash
# An always-on, self-deleting e2-small that runs scripts/orchestrate.sh, so long TPU
# campaigns do not depend on a laptop staying awake (or on its upload speed).
#
#   scripts/orchestrator_vm.sh create <queue_file> <max_days> [concurrency]   (from your machine)
#   scripts/orchestrator_vm.sh status | logs | delete
#
# `create` bundles kwtfs/, configs/, scripts/, the lock file and the queue to
# $KWTFS_BUCKET/orchestrator/bundle.tar.gz and boots the VM with this file as its
# startup script. On the VM it downloads the bundle, runs the queue, mirrors its
# console to $KWTFS_BUCKET/orchestrator/console.log, and deletes itself when the queue
# finishes or at the deadline (max_days), whichever comes first. The TPU runs it starts
# keep every TPU-side kill switch (heartbeat from this VM, deadline, hang guard).
# Cost: e2-small ~ $0.40/day.
set -uo pipefail
NAME=${KWTFS_ORCH_NAME:-kwtfs-orchestrator}  # a second queue needs its own name and KWTFS_LABEL
ZONE=${KWTFS_ORCH_ZONE:-us-central1-a}

if [ "${1:-}" = "--vm" ]; then  # ---- runs on the VM (startup script) ----
  md() { curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
  BUCKET=$(md kwtfs-bucket); PROJECT=$(md kwtfs-project); DEADLINE=$(md kwtfs-deadline); CONC=$(md kwtfs-conc)
  VMZONE=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/zone | sed 's#.*/##')
  W=/opt/kwtfs-orch; mkdir -p $W; cd $W
  log=$W/console.log
  bye() { echo "$(date -u +%FT%TZ) deleting orchestrator: $1" >> $log
          gcloud storage cp $log "$BUCKET/orchestrator/console.log" >/dev/null 2>&1
          gcloud compute instances delete "$NAME" --zone="$VMZONE" --project="$PROJECT" --quiet; }
  BUDGET=$(md kwtfs-budget); IDLE_H=$(md kwtfs-idle-hours); MAXFAIL=$(md kwtfs-max-failures)
  # Name, TPU label and zones are per orchestrator, so two queues never stop or bill each other's VMs.
  NAME=$(md kwtfs-orch-name); NAME=${NAME:-kwtfs-orchestrator}
  LABEL=$(md kwtfs-label); LABEL=${LABEL:-1}; export KWTFS_LABEL=$LABEL
  ZONES=$(md kwtfs-zones)
  ZONES=${ZONES:-"us-west1-c us-south1-a us-south1-c us-central1-a us-central1-b us-central1-c us-east1-c us-east1-d us-west4-a"}
  # Stop everything: end the queue, delete every kwtfs TPU VM (their checkpoints and
  # outputs are already in GCS), save the console, then delete this VM.
  stop_all() {
    echo "$(date -u +%FT%TZ) WATCHDOG STOP: $1" >> $log
    pkill -f orchestrate.sh; pkill -f run_until_done.sh; pkill -f launch_any.sh; pkill -f "tpu.sh"
    for z in $ZONES; do
      for v in $(gcloud compute tpus tpu-vm list --zone=$z --project="$PROJECT" --filter="labels.kwtfs=$LABEL" \
                 --format='value(name)' 2>/dev/null); do
        gcloud compute tpus tpu-vm delete "$v" --zone=$z --project="$PROJECT" --quiet --async >> $log 2>&1
      done
    done
    bye "watchdog: $1"; }
  # Watchdog, every 10 min:
  #   idle    no TPU VM READY (training) for IDLE_H hours -> stop
  #   budget  TPU VM-hours seen READY x spot price >= BUDGET USD -> stop
  #   errors  MAXFAIL jobs that gave up or were refused -> stop
  (
    spent=0; last_busy=$(date +%s)
    while true; do
      sleep 600
      busy=0
      for z in $ZONES; do
        while read -r name state accel spot; do
          [ "$state" = READY ] || continue
          busy=1; fam=${accel%-*}; chips=${accel##*-}
          if [ "$spot" = True ]; then rate=$([ "$fam" = v6e ] && echo 0.66 || echo 0.52)  # spot, conservative USD/chip-h
          else rate=$([ "$fam" = v6e ] && echo 2.70 || echo 1.20); fi                          # on-demand
          spent=$(awk "BEGIN{print $spent + $rate * $chips / 6}")  # 10 minutes
        done < <(gcloud compute tpus tpu-vm list --zone=$z --project="$PROJECT" --filter="labels.kwtfs=$LABEL" \
                   --format='value(name,state,acceleratorType,schedulingConfig.spot)' 2>/dev/null)
      done
      [ $busy = 1 ] && last_busy=$(date +%s)
      fails=$(cat /opt/kwtfs-orch/orch_logs/*.log 2>/dev/null | grep -cE "gave up after|launcher refused")
      echo "$(date -u +%FT%TZ) watchdog: tpu_busy=$busy est_spend=\$$spent fails=$fails" >> $log
      awk "BEGIN{exit !($spent >= $BUDGET)}" && stop_all "budget \$$BUDGET reached (est \$$spent)"
      [ $(( $(date +%s) - last_busy )) -ge $(( IDLE_H * 3600 )) ] && stop_all "no TPU training for ${IDLE_H}h"
      [ "$fails" -ge "$MAXFAIL" ] && stop_all "$fails jobs failed"
    done
  ) &
  ( now=$(date +%s); [ "$DEADLINE" -gt "$now" ] && sleep $((DEADLINE - now)); stop_all "deadline" ) &
  ( while true; do sleep 120; gcloud storage cp $log "$BUCKET/orchestrator/console.log" >/dev/null 2>&1; done ) &
  {
    echo "$(date -u +%FT%TZ) orchestrator up; deadline $(date -u -d @$DEADLINE +%FT%TZ)"
    gcloud storage cp "$BUCKET/orchestrator/bundle.tar.gz" . && tar -xzf bundle.tar.gz
    export KWTFS_PROJECT=$PROJECT KWTFS_BUCKET=$BUCKET
    bash scripts/orchestrate.sh queue.txt "$CONC"
  } >> $log 2>&1
  bye "queue finished"
  exit 0
fi

# ---- runs on your machine ----
cd "$(dirname "$0")/.."
: "${KWTFS_PROJECT:?}" "${KWTFS_BUCKET:?}"
BUCKET=${KWTFS_BUCKET%/}
case "${1:-}" in
create)
  queue=$2; days=$3; conc=${4:-6}
  budget=${KWTFS_BUDGET_USD:-130}; idle=${KWTFS_IDLE_HOURS:-6}; maxfail=${KWTFS_MAX_FAILURES:-3}
  tmp=$(mktemp -d); cp "$queue" "$tmp/queue.txt"
  tar --exclude=__pycache__ -czf "$tmp/bundle.tar.gz" kwtfs configs scripts requirements-tpu.lock -C "$tmp" queue.txt
  gcloud storage cp "$tmp/bundle.tar.gz" "$BUCKET/orchestrator/bundle.tar.gz"
  deadline=$(( $(date +%s) + days * 86400 ))
  # The startup script writes this file onto the VM and runs its --vm branch.
  { echo '#!/bin/bash'; echo "cat > /opt/kwtfs-orch.sh <<'KWTFS_EOF'"; cat "$0"; echo 'KWTFS_EOF'
    echo 'bash /opt/kwtfs-orch.sh --vm'; } > "$tmp/startup.sh"
  sf="$tmp/startup.sh"; command -v cygpath >/dev/null && sf=$(cygpath -w "$sf")  # gcloud on Windows
  gcloud compute instances create "$NAME" --project="$KWTFS_PROJECT" --zone="$ZONE" \
    --machine-type=e2-small --image-family=debian-12 --image-project=debian-cloud \
    --scopes=https://www.googleapis.com/auth/cloud-platform --labels=kwtfs=1 \
    --metadata="kwtfs-bucket=$BUCKET,kwtfs-project=$KWTFS_PROJECT,kwtfs-deadline=$deadline,kwtfs-conc=$conc,kwtfs-budget=$budget,kwtfs-idle-hours=$idle,kwtfs-max-failures=$maxfail,kwtfs-orch-name=$NAME,kwtfs-label=${KWTFS_LABEL:-1},kwtfs-zones=${KWTFS_ORCH_ZONES:-}" \
    --metadata-from-file=startup-script="$sf" ;;
status) gcloud compute instances list --project="$KWTFS_PROJECT" --filter="name=$NAME" ;;
logs)   gcloud storage cat "$BUCKET/orchestrator/console.log" | tail -n "${2:-40}" ;;
delete) gcloud compute instances delete "$NAME" --zone="$ZONE" --project="$KWTFS_PROJECT" --quiet ;;
*) sed -n 2,16p "$0"; exit 1 ;;
esac
