# BCPG full-chunk exploratory result (2026-11-10)

## Question

Does attack-disjoint benign behavior geometry predict which pretrained VLA
targets respond similarly to the same frozen OpenVLA physical attack bank?

This run replaces the earlier first-action-only representation with the full
variable-length action chunk. It resamples complete chunks, integrates their
6-D motion commands into a command-space path, and removes each model's
`task_id x phase_id` mean before constructing mutual-kNN topology.

## Frozen inputs

- Benign union: 3,600 unique BETA-S observations from all seven qualified
  pretrained target VLAs (`betg-beta-goal-union-52972`).
- Static responses: seven matched model responses from array job `52973`.
- Attack outcomes: 98 frozen OpenVLA placements, five target repeats, seven
  targets (3,430 replays; jobs `52860` and `52970`).
- Geometry job: `53157` (completed).
- Exact-QAP job: `53172` (completed).
- Code revision used by compute jobs: `05186ff0011548653971d7665038ebe74c3eda4b`.

## Result

The registered primary test was full cumulative-motion chunk topology after
task/phase residualization against strict, source-strength-residualized attack
profile similarity:

- Spearman QAP statistic: **0.1143**
- Exact one-sided QAP p-value (7! = 5,040 permutations): **0.3357**
- Benjamini-Hochberg q-value across registered tests: **0.7115**

No registered test was significant. The largest uncorrected pattern used the
mean topology at the predeclared interaction phases (`path_q040`, `path_q060`,
`path_q080`): strict rho = 0.2636, p = 0.1994. However, the corresponding
partial association after controlling target task-success similarity was only
rho = 0.0297, p = 0.4740. Thus the apparent phase signal is better explained
by ordinary task-capability concordance than by attack-specific transfer.

## Interpretation

This negative result rules out a useful shortcut: simply retaining more of the
nominal action chunk does not solve the prediction problem on this panel. The
next registered pilot therefore measures a local *response field* rather than
another point estimate of behavior: central finite differences of complete
action paths under small paired brightness and camera-translation nuisances.
That black-box fingerprint remains attack-free and works across heterogeneous
VLA architectures. Internal latent representations will be evaluated as a
separate white-box track only where equivalent architectural stages can be
defined.

This run is exploratory because the original attack outcomes had already been
inspected before the full-chunk metric family was proposed. A held-out suite or
new frozen attack bank is required for a confirmatory CVPR claim.
