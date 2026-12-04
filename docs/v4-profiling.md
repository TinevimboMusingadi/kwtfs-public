# v4 profiling: pilot P1 and the full ladder run

Written 2026-12-04. The spec is section 8 and 12 of `docs/v4-data-plan.md`. Nothing here has been run yet: creating spot machines needs the user's go-ahead.

## Code

- `kwtfs/data/profile_vllm.py`: the profiler on vLLM with prefix caching.
  - **Prompts:** the same as v3 (`profile.prompt`).
  - **jev:** the full letter distribution from next-token logprobs; `p_gold` (soft) and `jev_correct` (argmax) are both stored.
  - **direct and cot:** K = 4 at temperature 0.7, top_k 50.
  - **Caps:** direct uses the evaluator's 48-token cap, so profiling and evaluation share one constant (gap G4); cot is capped at 256.
  - **Top-up:** 8 more samples when the half-labels disagree or the margin is under 0.10.
  - **Stored per completion:** the text, whether it is correct, tokens and seconds.
  - **Resume:** it continues from `profile.jsonl`, which is mirrored to GCS after every chunk.
- `kwtfs/data/equivalence.py`: the mandatory check before the full run. It compares against the stored v3 profile; to pass, jev letters must agree on at least 99% of items, accuracy must agree within sampling error, and token counts within 5%.
- `kwtfs/data/pilot_v4.py`: the pilot set, `pilot_800.jsonl` (on GCS under `v4/corpus/`). It holds 300 frozen v3 items for the equivalence check and 500 v4 items spread over every source and generator.
- `scripts/gpu_profile_vm.sh`: one self-deleting spot T4 VM.
  - It runs the sizes in turn and mirrors each chunk to `gs://tpu-builder1-kwtfs/v4/profiles/<run>/<size>/`.
  - It deletes itself when the queue finishes, on any error, or at a deadline in hours.
- Tests: `tests/test_profile_vllm.py`, with a fake engine, so no GPU is needed.

## Quota and prices (checked 2026-12-04)

Spot GPU quota in us-central1 for tpu-builder1: 8 T4, 16 L4 and 64 A100. Prices below are assumptions; the repo's watchdog already uses v6e $0.66 and v5e $0.52 per chip-hour.

| hardware | assumed spot USD/h (GPU + VM) |
|---|---|
| T4 + n1-standard-8 | about 0.20 |
| L4 + g2-standard-8 | about 0.30 |
| v6e-1 | about 0.66 |

An L4 has 24 GB, so it holds Qwen3-8B in bf16. That avoids vLLM-TPU for the 8B size.

## Estimate

Generated tokens per item per size, from plan 12.1:
- cot: 4 × 120;
- direct: 4 × 15;
- jev: 1;
- plus 35% for top-ups.

That makes about 730 tokens per item.

| run | items | tokens per size | time (T4 for 0.6B/1.7B/4B, L4 for 8B) | cost |
|---|---|---|---|---|
| pilot P1 | 800 | ~0.6M | ~25 min on one T4 for three sizes, ~15 min on one L4 for 8B, plus ~10 min setup each | under $1 |
| full run | ~40,500 (v4 splits + frozen v3 sets) | ~30M | 0.6B ~3 h, 1.7B ~4 h, 4B ~12 h on T4; 8B ~10 h on L4 | about $10-15 at the assumed prices |

The pilot replaces these throughputs with measured ones before the full run is approved.

## To run the pilot (after approval)

```
scripts/gpu_profile_vm.sh create gs://tpu-builder1-kwtfs/v4/corpus/pilot_800.jsonl "0.6B 1.7B 4B" 3
KWTFS_GPU_NAME=kwtfs-profile-l4 ... (8B on L4: same script with an L4 machine type)
python -m kwtfs.data.equivalence --v3 <stored v3 profile> --v4 runs/.../profile.jsonl
```

The equivalence check needs the stored v3 profiles (the 4B and 8B `profile.jsonl` from v3). They are not in any bucket the tpu-builder1 service account can see.
