# Same-union OpenVLA source-anchor result (2026-11-10)

## Design

OpenVLA and all seven pretrained target VLAs were queried on the identical
3,600 attack-disjoint BETA-S observations. Because OpenVLA emits one action per
query while several targets emit action chunks, this directed comparison uses
the common first 6-D motion command and gripper command. The primary predictor
was OpenVLA-to-target mutual-kNN topology overlap. The primary outcome was
strict attack-transfer success after partial-rank control for each target's
clean task-success rate.

Jobs `53159`, `53191`, and `53192` completed the OpenVLA collection, eight-model
geometry, and exact target-label permutation analysis respectively.

## Primary result

- Partial Spearman rho: **0.5818**
- Exact one-sided target-label permutation p-value: **0.0986** (5,040 permutations)
- Benjamini-Hochberg q-value: **0.5781**

The other source-distance families agreed in direction after controlling task
capability: CKA rho = 0.5445, first-action negative-RMSE rho = 0.5311, and
gripper agreement rho = 0.4045. None was statistically significant after
multiplicity correction.

## Interpretation

This is the first result in the current pipeline that supports the intended
directed hypothesis: a target whose ordinary response topology is closer to
the attack-source OpenVLA tends to retain more strict transfer success after
clean capability is controlled. It is not evidence sufficient for a paper
claim: there are only seven targets, the attack bank has one source, and these
attack outcomes were already inspected. Raw strict success is also highly
coupled to task success; the ratio `strict / task_success` does not reproduce
the partial-rank signal (rho = 0.0357), so robustness to the capability-control
definition must be established.

The appropriate next tests are: (1) the already submitted attack-free local
response-field fingerprint, (2) multiple pretrained attack sources, and (3) a
held-out attack bank or suite frozen before fitting the final predictor.
