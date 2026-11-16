# Manuscript claim ledger

This ledger separates frozen confirmatory evidence from exploratory analysis.
Every numerical statement in the main paper and supplement must trace to one
of the artifacts below.  A pending value remains absent from the manuscript
until its terminal artifact exists and passes integrity checks.

| Manuscript claim | Value/status | Authoritative source |
|---|---|---|
| Prospective cohort | 587 outcomes, 91 non-transfers, 45 semantic-scene clusters, seven target VLAs, source seeds 10--12 | `cluster_multiseed_confirmation/analysis-56231/multiseed-coverage-confirmation.json` (`fb4e4a1a...35c5`) |
| Frozen primary comparison | Base BA/MCC `.627/.193`; coverage BA/MCC `.718/.330` | same prospective report |
| Frozen primary deltas | BA `+.091`, 95% CI `[.035,.147]`; MCC `+.138`, 95% CI `[.054,.222]` | same prospective report, 20,000 semantic-scene cluster bootstrap draws |
| Recall diagnostics | Non-transfer recall `.571 -> .725`; transfer recall `.683 -> .712` | same prospective report |
| Prospective per-seed results | seed 10 BA delta `+.169`; seed 11 `-.003`; seed 12 `+.099` | same prospective report and nine `*_s10--12-paired-report.json` inputs |
| Calibration/discrimination | AUROC `.734 -> .792`; AP `.942 -> .958`; ECE `.089 -> .056`; Brier `.128 -> .119` | `cluster_multiseed_confirmation/cvpr-followup-56241/cvpr-followup-analysis.json` |
| Query-budget diagnostic | At 20%, non-transfer recall `.418` versus `.214` random expectation; mean first non-transfer query `2.83` versus `5.14` | same CVPR follow-up report |
| Global benign-distance negative result | Spearman rho `-.193`, p `.879` | same CVPR follow-up report |
| Exploratory interaction-only result | BA/MCC `.733/.356`; dropping interaction group `.593/.137` | same CVPR follow-up report |
| Strictly scene-novel diagnostic | 32 outcomes, four clusters; coverage-minus-base BA/MCC `+.017/+.024`, intervals include zero | same CVPR follow-up report |
| Compact 12-D independent confirmation | **Pending**: source seeds 13--15; may be promoted only if the frozen pooled BA/MCC gate beats both full-34 comparators | `cluster_multiseed_confirmation/COMPACT_INDEPENDENT_CONFIRMATION_PREREGISTRATION.md`; terminal artifact expected at `/resilience/ljk98/ContextVLA/artifacts/bcpg-compact-ms-analysis-56253/compact-independent-confirmation.json` |
| Qualitative TP/TN/FP/FN examples | Four logged exact-replay cases; videos are supporting evidence, not label sources | `paper/cvpr2027/supplementary_videos/README.md` and the source rollout manifests under `cluster_case_confirmation/visuals-55265/` |

## Claim boundaries

- The confirmed result supports new source-search and rollout randomness within
  the evaluated LIBERO task families; it does not establish cross-simulator or
  cross-embodiment generalization.
- All target predictions use attack-disjoint benign histories. Target C2 labels
  are opened only for evaluation.
- Strict transfer requires both nominal task success and the unsafe predicate
  in the same exact-placement replay.
- Calibration, ablation, query-ordering, suite-holdout, and compact seed 10--12
  analyses are exploratory unless a separately frozen experiment says
  otherwise.
