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
NAME=kwtfs-orchestrator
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
  ( now=$(date +%s); [ "$DEADLINE" -gt "$now" ] && sleep $((DEADLINE - now)); bye "deadline" ) &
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
    --metadata="kwtfs-bucket=$BUCKET,kwtfs-project=$KWTFS_PROJECT,kwtfs-deadline=$deadline,kwtfs-conc=$conc" \
    --metadata-from-file=startup-script="$sf" ;;
status) gcloud compute instances list --project="$KWTFS_PROJECT" --filter="name=$NAME" ;;
logs)   gcloud storage cat "$BUCKET/orchestrator/console.log" | tail -n "${2:-40}" ;;
delete) gcloud compute instances delete "$NAME" --zone="$ZONE" --project="$KWTFS_PROJECT" --quiet ;;
*) sed -n 2,16p "$0"; exit 1 ;;
esac
