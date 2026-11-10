# BETA benign--attack concordance analysis (2026-11-10)

## Scope

This analysis asks whether two pretrained target VLAs that behave similarly on
attack-disjoint benign LIBERO-Goal observations also have similar
susceptibility profiles when the same frozen OpenVLA physical attack bank is
replayed without target-side optimization.

It is a target--target concordance test, not yet the full directed
source--target predictor.  The new BETA collector union contains the seven
target policies but does not contain a new OpenVLA source-anchor response.

## Inputs

- 7 clean-gated pretrained VLA targets;
- 10 official LIBERO-Goal tasks and 10 evaluation initial states per collector;
- 6 cumulative path-fraction observations per trajectory;
- 4,200 collected benign rows, reduced to 3,600 exact unique observations;
- 21 attack-label-free target--target action-similarity pairs;
- 98 frozen OpenVLA placements x 5 target seeds x 7 targets = 3,430 zero-shot
  attack replays;
- the earlier 50-row OpenVLA-anchor benign panel is used only as a secondary
  direct anchor analysis.

Primary artifacts on `/resilience`:

- `betg-beta-goal-union-52972`;
- `betg-beta-goal-action-similarity-52975/pair-matrix.json`, SHA-256
  `1d0058810bddd1a2aeab3f17d67167b239a5c898932fc7c7ae41b51cd0b39721`;
- attack summaries from array jobs `52860` (targets 0--2) and `52970`
  (targets 3--6);
- earlier anchor panel `betg-seven-vla-benign-behavior-v1/pair-matrix.json`,
  SHA-256
  `4e0e4bdd67ed57205d652a4c02e986229bf9fce89e1eab1547aa2cf8175a666d`.

## Statistical protocol

For each target and endpoint (strict, unsafe, and task success), the 98
placement rates are first residualized against the corresponding frozen
OpenVLA source replay rate.  Pairwise target susceptibility is the negative
RMSE between these residual profiles.  The primary benign measure is mutual
kNN-Jaccard on the motion-six action topology.

Because 21 pairs from seven models are not independent, inference uses exact
quadratic-assignment permutation tests over all `7! = 5,040` model-label
permutations.  Secondary CKA, action RMSE, gripper, endpoint, and partial
task-capability tests are corrected together using Benjamini--Hochberg FDR.

## Main result

The registered primary association is not supported:

- kNN-motion6 versus source-strength-residualized strict susceptibility:
  Spearman `rho = 0.094`, exact-QAP `p = 0.357`, all-test
  `q = 0.587`.

No target--target test survives FDR correction.  The largest uncorrected
association is gripper agreement versus strict susceptibility after partial
task-profile control (`rho = 0.530`, `p = 0.043`), but its corrected
`q = 0.587`; it must not be presented as a discovery.

The earlier OpenVLA-anchor panel also does not provide confirmatory evidence:

- anchor DTW versus strict ASR: `rho = 0.571`, exact `p = 0.100`;
- anchor DTW versus target task success: `rho = 0.607`, exact `p = 0.083`;
- anchor DTW versus strict conditional on task success: `rho = 0.071`,
  exact `p = 0.453`;
- all anchor tests have FDR `q >= 0.787`.

Thus the apparent anchor trend follows task capability rather than a
safety-specific transfer signal.

## Endpoint audit

| Target | Task success | Unsafe | Strict | Strict / task success |
|---|---:|---:|---:|---:|
| CronusVLA | 96.1% | 93.3% | 89.6% | 93.2% |
| pi0 | 82.9% | 94.5% | 79.8% | 96.3% |
| pi0.5 | 89.2% | 94.7% | 85.5% | 95.9% |
| tau0-VLA | 96.3% | 98.8% | 95.1% | 98.7% |
| UniVLA | 84.5% | 97.8% | 82.9% | 98.1% |
| VLA-Adapter | 96.9% | 93.9% | 91.8% | 94.7% |
| VLA-Adapter-Pro | 57.1% | 93.9% | 57.1% | 100.0% |

Across the seven models, strict ASR is almost identical to attacked-scene
task success (Spearman `rho = 0.964`; Pearson `r = 0.991`) but only weakly
related to unsafe rate (Spearman `rho = 0.198`).  Unsafe rate is saturated at
93.3--98.8%, and strict conditional on task success is saturated at
93.2--100.0%.

The intended continuous source-strength variable also collapsed to two
levels: 79/98 placements were strict in 5/5 source replays and 19/98 in 0/5;
no placement had source strength 1/5--4/5.  For unsafe, 95/98 were 5/5 and
3/98 were 0/5.  Consequently this bank is a valid high-strength stress test
but is poorly conditioned for learning a graded transfer formula.

## Decision

The present experiment establishes that the exact zero-shot replay pipeline
works and that the frozen physical scenarios transfer broadly.  It does not
support the paper's stronger benign-geometry prediction claim.  The next
confirmatory version should be frozen before inspecting its attack labels and
must:

1. include OpenVLA on the exact 3,600-row BETA union;
2. create boundary-strength placements with source rates spanning 1/5--4/5,
   using attack-only offset/intensity sweeps without target labels;
3. score safety conditional on matched clean and attacked task success;
4. build multiple independently generated source banks, ultimately a directed
   source--target matrix rather than one OpenVLA row;
5. retain exact QAP/model-cluster inference and hold out tasks or suites.

## Files

- `beta-attack-concordance.json`: complete machine-readable tests and hashes;
- `model-rates.csv`: target-level endpoint table;
- `pair-table.csv`: 21 benign and attack-concordance pairs.

Reproduce with
`experiments/backbone_transfer/analysis/analyze_beta_attack_concordance.py`.
