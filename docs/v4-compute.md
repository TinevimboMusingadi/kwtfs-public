# v4 compute ledger

Spend on GCP project tpu-builder1 for the v4 corpus and training work started from this repo, spot prices.
Only runs named `v4-*` in `gs://tpu-builder1-kwtfs/v4/tpu` (1.7B and 4B), `.../v4/tpu8b` and `.../v4/tpu8b2` (8B), and `.../v4/eval`, `.../v4/eval8b`, `.../v4/eval8b2` and `.../v4/eval8b3` (evaluation) are counted, plus `v4a-*` / `v4a2-*` in `.../v4/evalA` and `.../v4/evalA2` (follow-up A) and `v4*` runs in `.../v4/probeC` (follow-up C: runs `v4c-*` and `v4-rl-4b-e3bh-*`, TPU label `v4c`), and `v4r1-*` in `.../v4/r1` and `v4r1b-*` in `.../v4/r1b` (R1, stopping step chosen on validation; TPU labels `v4r1`, `v4r1b`),
and `v4r3-*` in `.../v4/r3` (R3, 4B with a fast-heavy RL pool; TPU label `v4r3`),
plus the R4 spot L4 VMs `kwtfs-v4r4-*` (label `kwtfsr4`, outputs in `.../v4/r4`),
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
| R1 (2026-12-12/13): validation, 1.7B and 4B: 120 GRPO checkpoints (2 arms x 5 seeds x 6 steps, 5 stood in) + 2 SFT on val_v4 and v3 val, 12 jobs (`v4r1-val-*`, orchestrator `kwtfs-orch-r1`) | spot v5litepod-1 | 3.12 | scripts/v4_compute.sh (v4/r1, ledger copied to v4/r1/val_ledger) |
| R1: test, 1.7B at step 25 (10 adapters, 4 jobs `v4r1-test-*`, orchestrator `kwtfs-orch-r1t`) | spot v5litepod-1 | 1.02 | scripts/v4_compute.sh (v4/r1) |
| R1: validation, 8B: 60 checkpoints + SFT, 31 jobs of one or two adapters (`v4r1b-val-*`, `kwtfs-orch-r1b`; v6e spot was scarce, one job was preempted six times) | spot v6e-1 | 8.04 | scripts/v4_compute.sh (v4/r1b, ledger copied to v4/r1b/val_ledger) |
| R1: test, 8B at step 25 (10 one-adapter jobs `v4r1b-test-*`, `kwtfs-orch-r1bt`) | spot v6e-1 | 4.06 | scripts/v4_compute.sh (v4/r1b) |
| R1: orchestrators `kwtfs-orch-r1`, `-r1t`, `-r1b`, `-r1bt` (13.3 h in all) | GCE e2-small | 0.22 | $0.40/day |
| **R1 total** (caps: $12 for v4/r1, of which 4.14 used plus 0.06 orchestrators; $18 for v4/r1b, of which 12.10 used plus 0.16 orchestrators; the watchdog estimates, sampled every 10 minutes, were $4.94 and $8.25) | | **about 16.5 of the $30 cap** | |
| Total before R3: v4 corpus + training + evaluation + follow-ups A, B and C and R1 | | about 97.5 (main study about 61; follow-up A 4.0, B 8.5, C 6.9, R1 16.5, orchestrators under 0.3) | |
| R3 (2026-12-14/15): 4B profiles of 5,150 new generator items (run `r3-4b`, VM `kwtfs-r3-profile-l4`, 06:31-07:32 UTC) | spot L4 (g2-standard-8) | about 0.3 | 1.0 h x assumed $0.30/h |
| R3: GRPO, 4B E2 and E3b, seeds 0-4, 50 steps on the fast-heavy pool (`v4r3-rl-*`, orchestrators `kwtfs-orch-r3` and `-r3b`; includes about 3.4 for attempts preempted or stopped by the first $10.5 cap before their first checkpoint) | spot v5litepod-4 | 11.70 | scripts/v4_compute.sh (v4/r3, ledger merged into v4/r3/train_ledger_all) |
| R3: validation, 80 checkpoints + SFT on val_v4 and v3 val (`v4r3-val-*`, `kwtfs-orch-r3v`) | spot v5litepod-1 | 2.66 | scripts/v4_compute.sh (v4/r3, ledger v4/r3/val_ledger) |
| R3: test at the chosen steps, 10 adapters + SFT (`v4r3-test-*`, `kwtfs-orch-r3t`) | spot v5litepod-1 | 2.47 | scripts/v4_compute.sh (v4/r3) |
| R3: orchestrators `kwtfs-orch-r3`, `-r3b`, `-r3v`, `-r3t` (about 10.7 h in all) | GCE e2-small | 0.18 | $0.40/day |
| **R3 total** (TPU cap raised from $15 to $22 on the watchdog estimate after the first stop; watchdog estimates $10.75 + $4.16 + $3.47 + $3.38 = $21.76) | | **about 17.3** | |
| R4 stage 1 (2026-12-14): thinking-budget feasibility, 2,043 items (1,500 train-pool + val_v4), cot at 32-256 and native thinking at 128-512, plus last-token hidden states; one VM per size (`kwtfs-v4r4-1-7b` 0.52 h, `-4b` 1.02 h, `-8b` 2.92 h, us-east1-c, no preemptions, all self-deleted) | spot L4 (g2-standard-8) | about 1.34 (4.46 VM-hours x assumed $0.30/h; cap $12) | VM console logs in gs://tpu-builder1-kwtfs/v4/r4/ |
| R2 (2026-12-14/15): training, 1.7B and 4B: 12 GRPO reruns of 50 steps, seeds 0-2 (`v4r2-rl-*`, `kwtfs-orch-r2`, which hit its $12 watchdog cap with 10 runs done; the last two on `kwtfs-orch-r2s2`); many spot preemptions | spot v5litepod-4 | 13.13 (10.32 + 2.81) | scripts/v4_compute.sh (v4/r2 train_ledger, stage2_ledger) |
| R2: validation, 1.7B and 4B: steps 5-50 of the 12 reruns on val_v4 and v3 val (`v4r2-val-*`; the two E2 seed-2 jobs stopped after steps 5-20 and 5-25) | spot v5litepod-1 | 3.10 (2.19 + 0.91) | scripts/v4_compute.sh (v4/r2 stage2_ledger, test_ledger) |
| R2: test, 1.7B and 4B at the chosen E3b step 20 (`v4r2-test-*`; a failed and two cancelled jobs, two jobs cut short by the working machine's restart, and the rerun of what they left on `kwtfs-orch-r2t3`) | spot v5litepod-1 | about 1.60 (0.21 + 0.62 and 0.28 for the two cut-short jobs, timed to their last log upload, + 0.49) | scripts/v4_compute.sh (v4/r2 test_ledger, direct_ledger, live) |
| R2: training, 8B: 6 GRPO reruns of 50 steps, seeds 0-2 (`kwtfs-orch-r2b`) | spot v6e-4 | 10.47 | scripts/v4_compute.sh (v4/r2b train_ledger) |
| R2: validation, 8B: 48 adapters in 24 two-adapter jobs (`kwtfs-orch-r2bv`) plus one re-scored adapter | spot v6e-1 | 4.69 (4.58 + 0.11) | scripts/v4_compute.sh (v4/r2b val_ledger, live) |
| R2: test, 8B at the chosen steps (E2 20, E3b 30; 4 jobs, `kwtfs-orch-r2bt`) | spot v6e-1 | 1.21 | scripts/v4_compute.sh (v4/r2b, live) |
| R2: orchestrators `kwtfs-orch-r2`, `-r2s2`, `-r2t`, `-r2t3`, `-r2b`, `-r2bv`, `-r2bt` (about 18 h in all) | GCE e2-small | 0.30 | $0.40/day |
| **R2 total** (cap $35: $21 for v4/r2 after a raise from $17, the rest for v4/r2b; watchdog estimates 19.24 for v4/r2 and 13.86 for v4/r2b) | | **about 34.5 of the $35 cap** (v4/r2 17.83, v4/r2b 16.37, orchestrators 0.30) | |
| **Total, v4 corpus + training + evaluation + follow-ups A, B and C, R1, R2, R3 and R4 stage 1** | | **about 150.6 of the $500 budget** (main study about 61; follow-up A 4.0, B 8.5, C 6.9, R1 16.5, R2 34.5, R3 17.3, R4 1.3, orchestrators under 0.8) | |

Caps in force: orchestrator (A, finished) stopped at an estimated $80, (B, 8B) at $40, eval at $30, follow-up B training (kwtfs-orch-8b2) at $40 and its eval rerun (kwtfs-orch-eval8b3) at $10, follow-up A at $8 (kwtfs-orch-a) and $2 (kwtfs-orch-a2), follow-up C at $18 (kwtfs-orch-c), R1 at $12 (kwtfs-orch-r1, then $8 for kwtfs-orch-r1t) and $18 (kwtfs-orch-r1b, then $12 for kwtfs-orch-r1bt), using the watchdog's conservative
rates ($0.52 per v5e chip-hour, $0.66 per v6e chip-hour); real spot rates are $0.359 and $0.584.

Note: two orchestrators shared the 8B bucket, and the later one overwrote the earlier one's run ledger mirror, so `scripts/v4_compute.sh` now undercounts 8B. The 8B rows above use the figure measured before that, plus an estimate for the later hours.

Follow-up B used its own prefixes and labels (v4/tpu8b2 with label v48b2, v4/eval8b3 with label v4e8b3), so its ledgers do not overlap the earlier ones. The failed eval in v4/eval8b2 was started by the tpu8b2 orchestrator, so `scripts/v4_compute.sh` reads its ledger from there.

R1 used its own prefixes and labels (v4/r1 with label v4r1, v4/r1b with label v4r1b), with one orchestrator per bucket at a time. Each bucket had a second orchestrator for its test stage after the first had deleted itself. Before each started, the first one's ledger mirror was copied to `<bucket>/val_ledger`, because a new orchestrator overwrites the mirror. `scripts/v4_compute.sh` reads both. Its figures count each VM segment from GUARD_OK to its end, preempted segments included, so they are higher than the watchdog's 10-minute samples, which miss short-lived VMs.

R3 used its own prefix and label (v4/r3, label v4r3), with one orchestrator at a time. The first training orchestrator stopped at its $10.5 cap with six of ten runs done. The coordinator raised the R3 total to $22 on the watchdog estimate. The other four runs then finished on `kwtfs-orch-r3b`, followed by validation (`-r3v`, cap $3.9) and test (`-r3t`, cap $3.6). Each later orchestrator overwrites the ledger mirror, so before each one started the mirror was copied: to `v4/r3/train_ledger` and `train_ledger_b` (merged into `train_ledger_all`), and to `val_ledger`. The L4 profiling VM wrote its chunks and console log under `v4/r3/v4/profiles/r3-4b/`.

R2 used its own prefixes and labels (v4/r2 with label v4r2, v4/r2b with label v4r2b) and one orchestrator per bucket at a time. Before each new orchestrator started, the previous ledger mirror was copied (v4/r2: train_ledger, stage2_ledger, test_ledger; v4/r2b: train_ledger, val_ledger). The two 1.7B/4B training runs that the first orchestrator left unfinished were dropped from train_ledger/spend.csv (full copy in spend_full.csv) and their earlier segments added to stage2_ledger, so they are counted once. One test job was launched from the working machine (ledger in v4/r2/direct_ledger). That machine restarted at about 00:16 UTC on 2026-12-15, and two test VMs that it kept alive were lost without writing logs/REASON; scripts/v4_compute.sh times those two to "now", so the figures above time them to their last log upload instead. v4/r2 training cost more than planned because spot v5e was preempted often on 2026-12-14. The watchdog cap for v4/r2 was raised from 7 to 1 after the first orchestrator stopped at 2, keeping the R2 total inside 5.
