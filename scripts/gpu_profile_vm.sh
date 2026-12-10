#!/usr/bin/env bash
# A self-deleting spot T4 VM that profiles one or more Qwen3 sizes with vLLM
# (kwtfs/data/profile_vllm.py) and mirrors every chunk to GCS.
#
#   scripts/gpu_profile_vm.sh create <items_gcs_path> <sizes> [max_hours]   (from your machine)
#       e.g. create gs://tpu-builder1-kwtfs/v4/corpus/pilot_800.jsonl "0.6B 1.7B 4B" 6
#   scripts/gpu_profile_vm.sh status | logs | delete
#
# The VM runs the sizes one after another, writes runs/<size>/profile.jsonl to
# $BUCKET/v4/profiles/<run>/<size>/, and deletes itself when the queue finishes, on
# any error, or at the deadline (max_hours, default 6), whichever comes first.
# A preempted spot VM is deleted (no stopped disk left billing); re-running `create`
# resumes from the profile already on GCS.
# Cost (spot, us-central1, assumed): T4 ~$0.12/h + n1-standard-8 ~$0.08/h ~ $0.20/h;
# one L4 on g2-standard-8 ~$0.30/h (KWTFS_GPU_MACHINE / _ACCEL / _DTYPE to switch).
set -uo pipefail
PROJECT=${KWTFS_PROJECT:-tpu-builder1}
BUCKET=${KWTFS_BUCKET:-gs://tpu-builder1-kwtfs}
ZONE=${KWTFS_GPU_ZONE:-us-central1-a}
NAME=${KWTFS_GPU_NAME:-kwtfs-profile-t4}
MACHINE=${KWTFS_GPU_MACHINE:-n1-standard-8}       # g2-standard-8 for one L4
ACCEL=${KWTFS_GPU_ACCEL:-nvidia-tesla-t4}         # nvidia-l4 for the 8B size
DTYPE=${KWTFS_GPU_DTYPE:-float16}                 # T4 has no bf16; bfloat16 on L4
IMAGE_FAMILY=${KWTFS_GPU_IMAGE:-common-cu129-ubuntu-2204-nvidia-580}

# GCE runs the startup script with no arguments: it is on the VM when the
# metadata server answers with this run's attributes.
on_vm() { [ "${1:-}" = "--vm" ] || { [ $# -eq 0 ] && curl -s -f -m 2 -H "Metadata-Flavor: Google" \
  "http://metadata.google.internal/computeMetadata/v1/instance/attributes/kwtfs-run" >/dev/null 2>&1; }; }
if on_vm "$@"; then  # ---- runs on the VM (startup script) ----
  md() { curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
  BUCKET=$(md kwtfs-bucket); ITEMS=$(md kwtfs-items); SIZES=$(md kwtfs-sizes); RUN=$(md kwtfs-run)
  DEADLINE=$(md kwtfs-deadline); DTYPE=$(md kwtfs-dtype)
  VMZONE=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/zone | sed 's#.*/##')
  VMNAME=$(curl -s -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/instance/name)
  W=/opt/kwtfs; mkdir -p $W; cd $W; log=$W/console.log
  bye() { echo "$(date -u +%FT%TZ) deleting VM: $1" >> $log
          gcloud storage cp $log "$BUCKET/v4/profiles/$RUN/console-$VMNAME.log" >/dev/null 2>&1
          gcloud compute instances delete "$VMNAME" --zone="$VMZONE" --quiet; }
  ( while [ "$(date +%s)" -lt "$DEADLINE" ]; do sleep 60; done; bye "deadline" ) &
  trap 'bye "error on line $LINENO"' ERR
  {
    gcloud storage cp "$BUCKET/v4/code/bundle.tar.gz" . && tar xzf bundle.tar.gz
    gcloud storage cp "$ITEMS" items.jsonl
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -q && apt-get install -y -q python3-pip python3-venv
    python3 -m venv /opt/venv && . /opt/venv/bin/activate
    pip install -q --upgrade pip && pip install -q vllm pandas pyarrow tokenizers "huggingface-hub<1"
    python3 -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0))"
    for size in $SIZES; do
      out=runs/$size; mkdir -p $out
      gcloud storage cp "$BUCKET/v4/profiles/$RUN/$size/profile.jsonl" $out/ 2>/dev/null || true
      python3 -m kwtfs.data.profile_vllm --model "Qwen/Qwen3-$size" --items items.jsonl \
        --out $out --dtype "$DTYPE" --gcs "$BUCKET/v4/profiles/$RUN/$size"
    done
  } >> $log 2>&1
  bye "queue finished"
  exit 0
fi

case "${1:-}" in
  create)
    ITEMS=${2:?items gcs path}; SIZES=${3:?sizes, e.g. "0.6B 1.7B 4B"}; HOURS=${4:-6}
    RUN=${KWTFS_RUN:-$(date -u +%Y%m%d-%H%M)}
    tar czf /tmp/kwtfs-bundle.tar.gz kwtfs configs scripts pyproject.toml
    gcloud storage cp /tmp/kwtfs-bundle.tar.gz "$BUCKET/v4/code/bundle.tar.gz"
    gcloud compute instances create "$NAME" --project="$PROJECT" --zone="$ZONE" \
      --machine-type="$MACHINE" --accelerator=type="$ACCEL",count=1 \
      --provisioning-model=SPOT --instance-termination-action=DELETE \
      --maintenance-policy=TERMINATE --boot-disk-size=100GB \
      --image-family="$IMAGE_FAMILY" --image-project=deeplearning-platform-release \
      --scopes=cloud-platform --labels=kwtfs=1 \
      --metadata=install-nvidia-driver=True,kwtfs-bucket="$BUCKET",kwtfs-items="$ITEMS",kwtfs-sizes="$SIZES",kwtfs-run="$RUN",kwtfs-dtype="$DTYPE",kwtfs-deadline=$(( $(date +%s) + HOURS * 3600 )) \
      --metadata-from-file=startup-script="$0" || exit 1  # e.g. ZONE_RESOURCE_POOL_EXHAUSTED
    echo "run $RUN -> $BUCKET/v4/profiles/$RUN/" ;;
  status) gcloud compute instances list --project="$PROJECT" --filter="labels.kwtfs=1" ;;
  # status lists every kwtfs VM in every zone
  logs) gcloud storage cat "$BUCKET/v4/profiles/*/console*.log" 2>/dev/null | tail -50 ;;
  delete) gcloud compute instances delete "$NAME" --zone="$ZONE" --project="$PROJECT" --quiet ;;
  *) sed -n 2,13p "$0" ;;
esac
