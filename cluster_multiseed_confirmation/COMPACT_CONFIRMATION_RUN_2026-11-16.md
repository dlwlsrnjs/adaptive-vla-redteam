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

## Frozen outputs

- Logs: `/resilience/ljk98/ContextVLA/logs/bcpg-compact-*.out`
- Source artifacts: `/resilience/ljk98/ContextVLA/outputs/experiments/bcpg-compact-ms-*`
- Frozen banks: `/resilience/ljk98/ContextVLA/artifacts/bcpg-compact-ms-freeze-*`
- Final analysis: `/resilience/ljk98/ContextVLA/artifacts/bcpg-compact-ms-analysis-56253/`
- Local mirror after completion:
  `cluster_multiseed_confirmation/compact-analysis-56253/`

The paper must retain the 12-feature result as exploratory unless the final
analysis completes and passes the preregistered pooled BA/MCC gate against both
the full coverage model and the unaugmented baseline.
