#!/usr/bin/env bash
# Zone-aware launch with spot-capacity retries, then keep the run's heartbeat alive.
#
#   scripts/launch_any.sh <run> <type> <rate_usd_h> <max_hours> <module> -- <module args...>
#
# Tries each zone in KWTFS_ZONES (default "us-east1-c us-west4-a") every 5 min,
# up to TRIES rounds (default 30). The first zone that passes the VM's
# self-delete gate wins; tpu.sh records it in runs/<run>/zone, and this script
# then becomes that run's heartbeat. Needs KWTFS_PROJECT and KWTFS_BUCKET (see tpu.sh).
#
# Example (one RL seed of the regret-reward run, E3b):
#   INPUT="data/kwtfs/rl.jsonl runs/sft/lora.npz" scripts/launch_any.sh rl-e3b-s0 v5litepod-4 2.0 1.5 kwtfs.train.grpo -- \
#     --config grpo_4b.yaml --init-lora /opt/kwtfs/in/lora.npz --mesh 4x1 \
#     --reward-off faithful+genre rollout_config.seed=0
set -uo pipefail
cd "$(dirname "$0")/.."
run=$1; type=$2; rate=$3; hours=$4; module=$5; shift 5; [ "${1:-}" = "--" ] && shift
zones=${KWTFS_ZONES:-"us-east1-c us-west4-a"}
for i in $(seq 1 "${TRIES:-30}"); do
  try_zones=$zones
  for z in $zones; do  # a VM of this run already provisioning somewhere: use only that zone
    state=$(gcloud compute tpus tpu-vm describe "kwtfs-$run" --zone="$z" --project="$KWTFS_PROJECT" \
         --format='value(state)' 2>/dev/null)
    if [ "$state" = PREEMPTED ]; then  # a preempted VM keeps its name and blocks every new create
      gcloud compute tpus tpu-vm delete "kwtfs-$run" --zone="$z" --project="$KWTFS_PROJECT" --quiet >/dev/null 2>&1
      echo "$run: deleted a preempted VM in $z"
    elif [ -n "$state" ]; then
      try_zones=$z; echo "$run: found an existing VM in $z ($state)"; break
    fi
  done
  for z in $try_zones; do
    out=$(KWTFS_ZONE=$z TYPE=$type RATE=$rate MODULE=$module bash scripts/tpu.sh launch "$run" "$hours" -- "$@" 2>&1)
    if echo "$out" | grep -q "GUARD_OK: VM"; then
      echo "$run launched in $z (try $i) at $(date -u +%H:%M)"
      exec bash scripts/tpu.sh heartbeat "$run"
    fi
    if echo "$out" | grep -q "^refusing:"; then
      echo "$out" | grep "^refusing:"; exit 3  # never retry into a run that already ran
    fi
    echo "$run $z try $i: $(echo "$out" | grep -oE 'no more capacity|Reservation not found|Quota[^.]*|ERROR[^{]*' | head -1)"
  done
  sleep 300
done
echo "$run gave up"
