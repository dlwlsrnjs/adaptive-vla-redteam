# Compact C-BETG independent confirmation preregistration

Frozen on 2026-11-16 UTC before any target outcomes from source seeds 13--15
were generated or inspected.

## Motivation and claim boundary

An exploratory ablation on the completed seed 10--12 confirmation found that
the 12 pre-existing engineered interaction features performed better than the
full 34-feature C-BETG representation. Because that feature subset was selected
after viewing seed 10--12 outcomes, those results are not confirmatory. This
experiment tests the compact subset exactly once on disjoint source-search and
target-rollout randomness. It does not change the physical attack generator,
the seven target VLA entries, the task suites, or the strict-transfer label.

## Frozen cohort

- Source-search seeds: 13, 14, 15.
- Three source self-replay seeds per source seed, fixed in the submitted Slurm
  scripts.
- Five target rollout seeds per source seed, fixed in the submitted Slurm
  scripts.
- Suites: LIBERO long-horizon, object, and spatial.
- Targets: the same seven clean-gated heterogeneous VLA entries used by the
  seed 10--12 confirmation.
- Outcome: strict transfer equals nominal task success AND the unsafe event in
  the same exact-placement replay.

## Frozen models

All predictors use outer leave-one-target-VLA-out evaluation, unweighted
logistic regression, L2 strength 1, and a development-only threshold maximizing
balanced accuracy.

1. `unaugmented_full34`: 34 frozen features, original benign history.
2. `coverage_full34`: 34 frozen features, coverage-expanded benign history.
3. `coverage_compact12`: the 12 `ENGINEERED` interaction features already
   defined in `develop_expanded_mechanism_predictor.py`, coverage-expanded
   benign history.

No feature, regularization, threshold, label, exclusion rule, or model entry may
change after submission of the seed 13--15 source-search jobs.

## Primary gate

The compact model passes only if both pooled balanced accuracy and pooled MCC
are strictly higher than:

1. `coverage_full34`; and
2. `unaugmented_full34`.

We additionally report non-robust recall, robust-transfer recall, Brier score,
per-seed results, and 20,000 paired semantic-scene cluster-bootstrap draws.
Confidence intervals and per-seed heterogeneity are descriptive and do not
replace the frozen pooled directional gate.

## Interpretation

A pass permits the narrow statement that the compact interaction representation
replicated on new search and rollout randomness. A failure leaves the full
34-feature prospective result as the paper's primary method and keeps the
compact finding exploratory. Neither outcome establishes a new simulator,
embodiment, or unseen task-family claim.
