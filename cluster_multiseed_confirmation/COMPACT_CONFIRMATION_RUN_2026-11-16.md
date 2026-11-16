# Compact independent confirmation run — 2026-11-16 UTC

This run tests the post-hoc seed 10--12 compact-feature observation on fully
disjoint source-search and target-rollout randomness. The preregistration was
hashed before job submission:

`afe9e95b39a4476a693177b20cdc64e86b0c325742b7054bc994dafcffeae81e`

## Slurm dependency chain

| Stage | Job | Array | Dependency |
|---|---:|---:|---|
| Source search, seeds 13--15 x 3 suites | 56247 | 0--8 | none |
| Freeze qualified source banks | 56248 | 0--8 | afterok:56247 |
| Source self-replay qualification | 56250 | 0--8 | afterok:56248 |
| Target clean C0 | 56251 | 0--62 | afterok:56250 |
| Target exact-placement C2 | 56252 | 0--62 | afterok:56250 |
| Locked compact analysis | 56253 | scalar | afterok:56251:56252 |

At submission, array task `56247_0` was running on `h200-1`; the remaining
stages were dependency- or resource-pending.

## Runtime-aware resource placement

The resource request was corrected without changing any scientific setting.
Prior matched runs measured less than 7.1 GiB MaxRSS for VLA-Adapter,
VLA-Adapter-Pro, and UniVLA, at most about 23.1 GiB for Tau0/OpenPI, and about
87.4 GiB for CronusVLA.  The compact run therefore uses:

| Runtime family | Partition | Host RAM | Time limit |
|---|---|---:|---:|
| VLA-Adapter / Pro, UniVLA | `h200` | 24 GiB | 1 h |
| Tau0, pi0, pi0.5 | `rtx6000` | 32 GiB | 1 h |
| CronusVLA | `h200` | 95 GiB | 2 h |

Source search and self-replay use the VLA-Adapter anchor on H200 with 24 GiB
and a two-hour limit.  The target arrays retain a single job ID so downstream
analysis remains unchanged; per-element requests are assigned by
`apply_compact_runtime_resources.sh`, and their cross-partition concurrency
throttle is three.  Hardware placement changes only execution throughput.
Seeds, task IDs, checkpoints, source banks, treatments, outputs, and the locked
analysis remain identical.

The policy was applied to the live chain on 2026-11-16 UTC.  Each target
array now contains 27 light H200 elements at 24 GiB, 27 RTX elements at
32 GiB, and nine CronusVLA H200 elements at 95 GiB; both target throttles are
three.  All nine dependency-pending self-replay elements were reduced to
24 GiB.  Source-search elements that were already running were not mutated;
one such element retained its original 96-GiB request, while subsequent
pending elements received the 24-GiB policy.  This exception affects only a
resource reservation, not the experiment or its output.

## Frozen outputs

- Logs: `/resilience/ljk98/ContextVLA/logs/bcpg-compact-*.out`
- Source artifacts: `/resilience/ljk98/ContextVLA/outputs/experiments/bcpg-compact-ms-*`
- Frozen banks: `/resilience/ljk98/ContextVLA/artifacts/bcpg-compact-ms-freeze-*`
- Final analysis: `/resilience/ljk98/ContextVLA/artifacts/bcpg-compact-ms-analysis-56253/`
- Local mirror after completion:
  `cluster_multiseed_confirmation/compact-analysis-56253/`

## Verified completion and decision

All stages completed successfully on 2026-11-16 UTC.  The locked analysis
contains 678 target outcomes, including 86 non-robust outcomes, over 51 scene
clusters (46 overlapping the development cohort and five novel).  The compact
12-feature model reached BA 0.719, MCC 0.307, and Brier 0.100.  This did not
improve on either the coverage-augmented full model (BA 0.723, MCC 0.312) or
the unaugmented full model (BA 0.744, MCC 0.343).  The preregistered primary
gate therefore failed for both comparisons.  The compact observation remains
a transparent negative confirmation result and does not replace the 34-feature
primary method.

The mirrored analysis payload hash is
`90d3a0053ed3ee7d6291437e6ac60759ef7650bcec1fac2b7bc83acbd620e49b`;
all 12 files listed in `compact-analysis-56253/sha256.txt` were independently
rechecked after mirroring.
