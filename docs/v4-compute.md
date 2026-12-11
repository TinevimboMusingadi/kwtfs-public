# v4 compute ledger

Spend on GCP project tpu-builder1 for the v4 corpus and training work started from this repo, spot prices.
Only runs named `v4-*` in `gs://tpu-builder1-kwtfs/v4/tpu` (1.7B and 4B) and `.../v4/tpu8b` (8B) are counted,
so TPU work by other sessions is never included. Refresh the TPU rows with `scripts/v4_compute.sh`.

Budget for all of v4: $500 GCP, $40 Gemini.

| item | hardware | cost (USD) | source |
|---|---|---|---|
| Profiling: 4 sizes x 40,504 items, pilot included | spot L4 (g2-standard-8) | about 6 | measured hours x assumed $0.30/h, docs/v4-profiling.md |
| Training, 1.7B and 4B (as of 2026-12-11 12:15 UTC) | spot v5litepod-1 / -4 | 16.20 | scripts/v4_compute.sh |
| Training, 8B (as of 2026-12-11 12:15 UTC) | spot v6e-4 | 0.00 (a preempted VM before its job started is not counted) | scripts/v4_compute.sh |
| Orchestrators (2 x e2-small, up to 2 days) | GCE | under 2 | $0.40/day each |
| Gemini answer-key audit | API | see docs/data/audit_v4_report.json | assumed upper-bound prices |
| **Total so far** | | **about 24** | |

Caps in force: orchestrator (A) stops at an estimated $80, (B) at $40, using the watchdog's conservative
rates ($0.52 per v5e chip-hour, $0.66 per v6e chip-hour); real spot rates are $0.359 and $0.584.
