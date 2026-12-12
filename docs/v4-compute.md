# v4 compute ledger

Spend on GCP project tpu-builder1 for the v4 corpus and training work started from this repo, spot prices.
Only runs named `v4-*` in `gs://tpu-builder1-kwtfs/v4/tpu` (1.7B and 4B), `.../v4/tpu8b` and `.../v4/tpu8b2` (8B), and `.../v4/eval`, `.../v4/eval8b`, `.../v4/eval8b2` and `.../v4/eval8b3` (evaluation) are counted, plus `v4a-*` / `v4a2-*` in `.../v4/evalA` and `.../v4/evalA2` (follow-up A) and `v4*` runs in `.../v4/probeC` (follow-up C: runs `v4c-*` and `v4-rl-4b-e3bh-*`, TPU label `v4c`),
so TPU work by other sessions is never included. Refresh the TPU rows with `scripts/v4_compute.sh`.

Budget for all of v4: $500 GCP, $40 Gemini.

| item | hardware | cost (USD) | source |
|---|---|---|---|
| Profiling: 4 sizes x 40,504 items, pilot included | spot L4 (g2-standard-8) | about 6 | measured hours x assumed $0.30/h, docs/v4-profiling.md |
| Training, 1.7B and 4B (final, 2026-12-11) | spot v5litepod-1 / -4 | 21.39 | scripts/v4_compute.sh |
| Training, 8B (final: SFT + 6 GRPO runs) | spot v6e-4 | about 22 (19.37 measured to 21:50 UTC, plus about 2.8 for the e3b-s1 recovery run after that) | scripts/v4_compute.sh |
| Wasted: an 8B v6e-4 VM held READY 13:09-14:50 UTC by a guard bug (fixed; no GUARD_OK, so not in scripts/v4_compute.sh) | spot v6e-4 | about 4 | 1.7 h x 4 chips x $0.584 |
| Evaluation, 1.7B and 4B (final, 2026-12-11) | spot v5litepod-1 | 3.24 | scripts/v4_compute.sh |
| Evaluation, 8B (final: sft, e2, e3b) | spot v6e-1 | about 1.9 (1.26 measured for sft and e2; e3b about 0.6) | scripts/v4_compute.sh |
| Training, 8B seeds 3 and 4 (follow-up B, 2026-12-12: 4 GRPO runs, 150 steps each, no preemptions) | spot v6e-4 | 6.56 | scripts/v4_compute.sh (v4/tpu8b2) |
| Wasted: 8B seed 3/4 eval as one 4-adapter job, preempted 8 times in us-east1-d during model load, gave up | spot v6e-1 | 0.81 | scripts/v4_compute.sh (v4/eval8b2, preempted segments) |
| Evaluation, 8B seeds 3 and 4 (one adapter per job, rerun) | spot v6e-1 | 1.17 | scripts/v4_compute.sh (v4/eval8b3) |
| Follow-up A (2026-12-12): 4B E2/E3b evaluated at GRPO steps 25, 50, 100 (30 adapters, 7 jobs) | spot v5litepod-1 | 3.98 (evalA 3.29, including 0.02 for the e3bat50 job that failed at boot; evalA2 0.69 for its rerun) | scripts/v4_compute.sh (buckets v4/evalA, v4/evalA2) |
| Orchestrators (e2-small, up to 2 days each; five in all, the two follow-up B ones ran about 4.7 h together) | GCE | under 3 | $0.40/day each |
| Gemini answer-key audit | API | see docs/data/audit_v4_report.json | assumed upper-bound prices |
| Follow-up C (4B hidden-state probe): Qwen3-4B hidden states for 15,543 items, run `v4c-hidden-4b` (34 min) | spot v5litepod-1 | 0.20 | GUARD_OK to REASON + 3 min, $0.359/chip-h |
| Follow-up C: GRPO e3bh, 5 seeds (`v4-rl-4b-e3bh-s0..s4`; s3 preempted once after 21 min and relaunched; 4.17 VM-hours in all) | spot v5litepod-4 | 5.99 | same |
| Follow-up C: evaluation of e3bh (`v4c-eval-4b-e3bh-012`, `-34`; 1.71 VM-hours) | spot v5litepod-1 | 0.61 | same |
| Follow-up C: orchestrator `kwtfs-orch-c`, two queues, 3.2 h in all | GCE e2-small | 0.05 | $0.40/day |
| **Follow-up C total** (cap $18; watchdog estimate at its conservative rates: $0.26 + $8.15) | | **about 6.9** | |
| **Total, v4 corpus + training + evaluation + follow-ups A, B and C** | | **about 81 of the $500 budget** (main study about 61; follow-up A 4.0, B 8.5, C 6.9, orchestrators under 0.3) | |

Caps in force: orchestrator (A, finished) stopped at an estimated $80, (B, 8B) at $40, eval at $30, follow-up B training (kwtfs-orch-8b2) at $40 and its eval rerun (kwtfs-orch-eval8b3) at $10, follow-up A at $8 (kwtfs-orch-a) and $2 (kwtfs-orch-a2), follow-up C at $18 (kwtfs-orch-c), using the watchdog's conservative
rates ($0.52 per v5e chip-hour, $0.66 per v6e chip-hour); real spot rates are $0.359 and $0.584.

Note: two orchestrators shared the 8B bucket, and the later one overwrote the earlier one's run ledger mirror, so `scripts/v4_compute.sh` now undercounts 8B. The 8B rows above use the figure measured before that, plus an estimate for the later hours.

Follow-up B used its own prefixes and labels (v4/tpu8b2 with label v48b2, v4/eval8b3 with label v4e8b3), so its ledgers do not overlap the earlier ones. The failed eval in v4/eval8b2 was started by the tpu8b2 orchestrator, so `scripts/v4_compute.sh` reads its ledger from there.
