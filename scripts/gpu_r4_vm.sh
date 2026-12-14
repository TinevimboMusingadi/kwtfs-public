#!/usr/bin/env bash
# R4 stage 1 (docs/v4-budget-feasibility.md): one self-deleting spot L4 VM per Qwen3
# size, running kwtfs/data/budget_r4.py (hidden states, then the budget profile).
#
#   scripts/gpu_r4_vm.sh upload                       (code bundle + items to $R4)
#   scripts/gpu_r4_vm.sh create <size> <zone> [max_hours] [chunk]
#       e.g. create 8B us-central1-a 5 16
#   scripts/gpu_r4_vm.sh status | logs <size> | delete <size> <zone>
#
# Everything lives under gs://tpu-builder1-kwtfs/v4/r4/ and every VM is named
# kwtfs-v4r4-<size> with the label kwtfsr4=1. The VM deletes itself when its job
# finishes, on any error, at the deadline (max_hours) or on spot preemption.
# Re-running `create` resumes from budget.jsonl / hidden.npz already on GCS.
# Cost: spot L4 on g2-standard-8, about $0.30/h assumed (docs/v4-profiling.md).
set -uo pipefail
PROJECT=tpu-builder1
R4=gs://tpu-builder1-kwtfs/v4/r4
IMAGE_FAMILY=common-cu129-ubuntu-2204-nvidia-580
gc() { env -u CLOUDSDK_AUTH_ACCESS_TOKEN gcloud "$@"; }

on_vm() { [ "${1:-}" = "--vm" ] || { [ $# -eq 0 ] && curl -s -f -m 2 -H "Metadata-Flavor: Google" \
  "http://metadata.google.internal/computeMetadata/v1/instance/attributes/kwtfs-r4-size" >/dev/null 2>&1; }; }
if on_vm "$@"; then  # ---- runs on the VM (startup script) ----
  md() { curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
  SIZE=$(md kwtfs-r4-size); DEADLINE=$(md kwtfs-deadline); CHUNK=$(md kwtfs-chunk)
  VMZONE=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/zone | sed 's#.*/##')
  VMNAME=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/name)
  W=/opt/kwtfs; mkdir -p $W; cd $W; log=$W/console.log; OUT=runs/$SIZE; G=$R4/$SIZE
  bye() { echo "$(date -u +%FT%TZ) deleting VM: $1" >> $log
          gcloud storage cp $log "$R4/console-$VMNAME.log" >/dev/null 2>&1
          gcloud compute instances delete "$VMNAME" --zone="$VMZONE" --quiet; }
  ( while [ "$(date +%s)" -lt "$DEADLINE" ]; do sleep 60; done; bye "deadline" ) &
  ( while sleep 300; do gcloud storage cp $log "$R4/console-$VMNAME.log" >/dev/null 2>&1; done ) &
  trap 'bye "error on line $LINENO"' ERR
  {
    echo "$(date -u +%FT%TZ) start $VMNAME $VMZONE size $SIZE chunk $CHUNK"
    gcloud storage cp "$R4/code/bundle.tar.gz" . && tar xzf bundle.tar.gz
    gcloud storage cp "$R4/items.jsonl" items.jsonl
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -q && apt-get install -y -q python3-pip python3-venv
    python3 -m venv /opt/venv && . /opt/venv/bin/activate
    pip install -q --upgrade pip && pip install -q "vllm==0.23.0" pandas pyarrow tokenizers "huggingface-hub<1"
    python3 -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0))"
    mkdir -p $OUT
    for f in budget.jsonl hidden.npz hidden_info.json; do gcloud storage cp "$G/$f" $OUT/ 2>/dev/null || true; done
    M="Qwen/Qwen3-$SIZE"
    if [ ! -f $OUT/hidden.npz ]; then
      python3 -m kwtfs.data.budget_r4 hidden --backend vllm --model $M --items items.jsonl --out $OUT \
        || python3 -m kwtfs.data.budget_r4 hidden --backend hf --model $M --items items.jsonl --out $OUT
      python3 -m kwtfs.data.budget_r4 check-hidden --model $M --items items.jsonl --out $OUT || true
      for f in hidden.npz hidden_info.json hidden_vllm_error.txt; do
        if [ -f $OUT/$f ]; then gcloud storage cp $OUT/$f "$G/$f"; fi; done
    fi
    python3 -m kwtfs.data.budget_r4 gen --model $M --items items.jsonl --out $OUT --chunk "$CHUNK" --gcs "$G"
    gcloud storage cp $OUT/budget.jsonl "$G/budget.jsonl"
    echo "$(date -u +%FT%TZ) done"
  } >> $log 2>&1
  bye "queue finished"
  exit 0
fi

case "${1:-}" in
  upload)
    tar czf /tmp/kwtfs-r4-bundle.tar.gz kwtfs configs scripts pyproject.toml
    gc storage cp /tmp/kwtfs-r4-bundle.tar.gz "$R4/code/bundle.tar.gz"
    gc storage cp "${2:-runs/r4/items.jsonl}" "$R4/items.jsonl" ;;
  create)
    SIZE=${2:?size}; ZONE=${3:?zone}; HOURS=${4:-5}; CHUNK=${5:-32}
    NAME=kwtfs-v4r4-$(echo "$SIZE" | tr 'A-Z.' 'a-z-')
    gc compute instances create "$NAME" --project="$PROJECT" --zone="$ZONE" \
      --machine-type=g2-standard-8 --accelerator=type=nvidia-l4,count=1 \
      --provisioning-model=SPOT --instance-termination-action=DELETE \
      --maintenance-policy=TERMINATE --boot-disk-size=100GB \
      --image-family="$IMAGE_FAMILY" --image-project=deeplearning-platform-release \
      --scopes=cloud-platform --labels=kwtfsr4=1 \
      --metadata=install-nvidia-driver=True,kwtfs-r4-size="$SIZE",kwtfs-chunk="$CHUNK",kwtfs-deadline=$(( $(date +%s) + HOURS * 3600 )) \
      --metadata-from-file=startup-script="$0" || exit 1
    echo "$NAME in $ZONE -> $R4/$SIZE/" ;;
  status) gc compute instances list --project="$PROJECT" --filter="labels.kwtfsr4=1" \
            --format="table(name,zone.basename(),status,creationTimestamp)" ;;
  logs) gc storage cat "$R4/console-kwtfs-v4r4-$(echo "${2:?size}" | tr 'A-Z.' 'a-z-').log" | tail -30 ;;
  delete) gc compute instances delete "kwtfs-v4r4-$(echo "${2:?size}" | tr 'A-Z.' 'a-z-')" \
            --zone="${3:?zone}" --project="$PROJECT" --quiet ;;
  *) sed -n 2,14p "$0" ;;
esac
