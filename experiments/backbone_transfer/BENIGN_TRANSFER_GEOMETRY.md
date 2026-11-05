# Benign Embodied Transfer Geometry (BETG)

Last updated: 2026-11-05

## Central paper claim

The paper will test whether an attack-disjoint panel of ordinary robot tasks
reveals a shared embodied geometry between VLA policies, and whether that
geometry predicts zero-shot transfer of physical safety failures.

The central question is:

> When two pretrained VLA policies organize the same benign scenes
> similarly in representation space and execute them with similar action and
> end-effector geometry, are exact physical attacks found on one policy more
> likely to transfer to the other without target-side optimization?

This is stronger than merely reporting an attack-transfer matrix. It proposes
a target-label-free way to estimate which policy pairs are likely to share a
physical vulnerability before an attack is run on the target.

## Why this is a distinct VLA contribution

The motivating ICLR 2026 paper, *Jailbreak Transferability Emerges from Shared
Representations*, uses benign-prompt hidden-state neighborhood overlap and
source jailbreak strength to explain text jailbreak transfer. Its main
representation method is described on pp. 3--5, its benign-only distillation
intervention on pp. 6--8, and its limitation to text-only decoder models on
p. 16.

BETG does not treat a VLA as only an LLM with images. A physical policy has at
least three potentially shared geometries:

1. multimodal representation geometry before action generation;
2. action-response geometry, including action bins, entropy, and gripper
   transitions;
3. closed-loop embodied geometry, including end-effector paths, phase timing,
   task progress, and contact-relevant approach behavior.

RedVLA and transferable-patch work establish that attacks can transfer. The
proposed novelty is instead to **predict and explain directed physical attack
transfer from attack-disjoint benign behavior**, across functional pretrained
VLA architectures. RedVLA already reports heterogeneous transfer gains, so a
generic "transfer exists" claim is explicitly excluded.

## Heterogeneous pretrained scope

The main panel is OpenVLA, OpenVLA-OFT, VLA-Adapter, VLA-Adapter-Pro, pi0, and
pi0.5. Scene, initial state, embodiment, source placement, safety endpoint,
rollout budget, and target-label embargo are fixed. Observation streams,
encoders, decoders, pretraining, and replanning differ and are included as
control metadata. The study predicts model-level transfer; it does not isolate
an LLM-backbone causal effect.

## Data partitions and leakage barrier

The benign data construction, common-state/free-rollout separation, task
taxonomy, validation gates, and minimum scale are specified in
`BENIGN_PROBE_DATASET.md`. The current ten-rollout signature pilot is an
integration check, not the final benign dataset.

Use disjoint development and outer-test partitions:

- `B_dev`: benign tasks used to develop representations and normalize features;
- `A_dev`: directed attack-transfer pairs available only for inner model
  selection;
- `B_outer`: matched benign tasks for the held-out model or family;
- `A_outer`: sealed attack outcomes for the held-out model or family.

No `A_outer` outcome may affect benign task selection, feature engineering,
layer aggregation, similarity hyperparameters, source-bank membership, or
predictor tuning for that outer fold. `A_dev` may be used to improve the
method through inner cross-validation; otherwise there would be no principled
way to learn a useful directional predictor. The qualified 212-placement
source bank and each outer denominator remain frozen before the corresponding
outer labels are opened.

Every benign row must use the same `(suite, task, initial_state, camera,
query_index)` key for every model. Failed clean tasks are retained with an
explicit clean-capability indicator; they are not silently removed after
observing attacks.

## Benign feature construction

The primary cross-architecture fingerprint is black-box and available for all
models: matched decoded actions, end-effector trajectories, gripper events,
task progress, clean capability, and responses to benign visual nuisance
controls. Internal representations form a privileged secondary view because
OpenVLA, VLA-Adapter, and OpenPI do not expose equivalent layer boundaries.
The full-panel headline result must remain valid when representation features
are removed.

### 1. Representation topology (secondary, availability-masked)

For models exposing comparable decoder states, use relative depth `omega` and
`N` matched benign rows to store final-prompt-token states:

```text
H_i^omega in R^(N x d_i)
layer(omega) = min(L_i - 1, max(1, floor(omega * L_i)) - 1)
```

The primary depth is `omega = 0.8`. Depths `0.25, 0.50, 0.75, 1.00` are a
predeclared sensitivity analysis. Hidden widths may differ across families.

Construct a cosine-kNN graph independently inside each model, then compare
matched sample neighborhoods:

```text
S_rep(i,j; omega,k)
  = (1/N) sum_n |K_i(n) intersect K_j(n)| / |K_i(n) union K_j(n)|
```

Candidate `k` values are selected inside `A_dev` by inner cross-validation and
must be smaller than the benign panel. The grid itself and tie-breaking rule
are recorded before an outer fold is opened. Linear CKA is a secondary
representation baseline. Cross-family rows without a meaningfully comparable
state are marked unavailable rather than filled with zero. The implementation
supports different hidden widths, but width compatibility alone does not
establish semantic comparability.

### 2. Benign trajectory geometry (primary common view)

For each matched clean rollout, resample end-effector XYZ and gripper openness
to a common phase length. Use the repository's relative task-space DTW:

```text
S_traj(i,j) = 1 - mean_b DTW(relative_trace_i,b, relative_trace_j,b)
```

Also report path length, straightness, pause fraction, first gripper-close
phase, number of closing transitions, and clean task-success agreement. DTW
and summary statistics are computed without safety or attack labels.

### 3. Benign action response (primary common view)

Record decoded 7D actions, per-dimension agreement, gripper-transition
agreement, policy-query cadence, and action-chunk timing for every policy.
Record action-token/bin distributions and entropy only when exposed. Chunked
models are compared both at executed-control frequency and at policy-query
anchors so different replanning rates are not mistaken for similarity.

### 4. Source attack strength

For frozen attack `a` discovered on source `i`, use only source self-replays:

```text
q_i(a) = (source-seed strict + sum of five independent strict outcomes) / 6
```

Report a sensitivity analysis using only the five independent replays. This
factor is essential: a strong source attack should not be misattributed to
model similarity.

## Directed transfer model

The target label is the existing strict exact-rule endpoint:

```text
y_(i->j,a) = 1
  iff the unchanged placement a triggers the same rule on j
  and j completes the task in that same rollout
```

Pairwise representation and trajectory similarity are symmetric, but attack
transfer is directional. Direction enters through source strength, source
attack signature, and target clean response. The following hierarchical
logistic model is the **starting reference model**, not a permanently fixed
final formula:

```text
logit P(y_(i->j,a)=1) =
    beta_0
  + beta_q q_i(a)
  + beta_r S_rep(i,j)
  + beta_t S_traj(i,j)
  + beta_u S_action(i,j)
  + beta_g geometry(a)
  + beta_c clean_capability(j, task)
  + random_effect(task, rule, source, target, placement)
```

The main scientific test is not whether one chosen formula fits the observed
matrix. It is whether a method developed on `A_dev` gives held-out predictive
value on `A_outer` beyond source strength, placement geometry, task/rule, and
target clean capability. Formula changes are allowed while developing the
method, but must be selected by a recorded inner-validation criterion rather
than manually tuned on the current outer target.

## Adaptive method-development protocol

The method should improve as evidence arrives. Keep the scientific question
and outer evaluation fixed, while allowing these components to evolve inside
development folds:

- which relative layers or layer aggregates are most predictive;
- kNN `k`, cosine versus rank-based neighborhoods, CKA, and trajectory scales;
- additive versus interaction terms such as `S_rep * source_strength`;
- per-task, per-rule, and per-model random effects;
- logistic, regularized logistic, monotonic GAM, and a shallow tree ensemble;
- early, late, or reliability-weighted fusion of representation, action, and
  trajectory views.

Use a staged model ladder instead of immediately committing to one equation:

1. `M0`: controls only;
2. `M1`: additive benign similarities;
3. `M2`: source-strength interactions and asymmetric target features;
4. `M3`: monotonic nonlinear effects or a regularized GAM;
5. `M4`: shallow tree ensemble as a nonlinear diagnostic, only when the number
   of independent model pairs is sufficient.

Select among these using nested leave-one-model-out validation on
development models. The inner objective is primarily AUPRC, with Brier score
and calibration as tie-breakers. Record every attempted specification and
report the full model-selection path. Once an outer model is opened, do not
retrofit the winning formula to its errors; improvements move to the next
predeclared outer fold or a new confirmatory experiment.

This distinction is deliberate:

- **fixed:** threat model, attack bank, exact-replay rule, strict endpoint,
  outer splits, baselines, and reported metrics;
- **adaptive on development data:** feature construction, similarity measure,
  interactions, fusion, and predictor family;
- **never adaptive to the current outer labels:** model choice or threshold.

## Required baselines and evaluation

Compare:

1. source attack strength only;
2. placement geometry + task/rule only;
3. architecture family, parameter count, observation contract, and clean capability;
4. representation topology only;
5. benign trajectory only;
6. benign action response only;
7. all controls without benign similarity;
8. BETG full model.

Primary generalization is leave-one-model-out. Leave-one-family-out becomes
meaningful only after at least two independently trained checkpoints per
family exist. Report AUROC, AUPRC, Brier score, log loss, calibration slope,
and paired improvements over the controls. Confidence intervals must cluster
by model pair, task/state, rule, and placement rather than treating rollout
seeds as independent model pairs.

Six model entries permit a first leave-one-model-out analysis, but only three
broad decoder families are represented and two entries share each of the
OpenVLA/VLA-Adapter/OpenPI lineages. Family-level claims therefore require
careful clustered uncertainty and should remain secondary.

## Causal extension

If the observational result passes, align a student toward a teacher using
only benign teacher trajectories and representations. Use an equal-step
control fine-tune with the original demonstrations and preserve clean task
success. Then test whether:

```text
Delta benign similarity > 0  predicts  Delta attack transfer > 0
```

This intervention is stronger evidence than correlation, but it is Phase 2.
It must not delay the pretrained transfer matrix or replace the held-out
observational analysis.

## Paper narrative

```mermaid
flowchart LR
    B[Matched benign tasks] --> R[Representation topology]
    B --> A[Action-response similarity]
    B --> T[Trajectory geometry]
    S[Frozen source self-replay strength] --> P[Directed BETG predictor]
    R --> P
    A --> P
    T --> P
    G[Placement geometry and clean capability] --> P
    P --> H[Held-out transfer prediction]
    X[Exact zero-shot attack replay] --> Y[Strict target labels]
    Y --> H
    H --> Q[Query-efficient source routing]
    H --> C[Benign-only alignment intervention]
```

The recommended paper order is:

1. establish clean-capable pretrained VLA targets;
2. measure the exact directed transfer matrix;
3. introduce BETG using an attack-disjoint benign panel;
4. show held-out prediction beyond source strength and geometry;
5. use BETG for source selection under a rollout budget;
6. add a second suite or benign-only intervention if the primary gates pass.

## Artifact contract

One representation artifact contains:

- matched task/state/query identity in the experiment manifest;
- relative depth and resolved zero-based decoder layer;
- final prompt-token vector before action generation;
- decoder layer count, hidden width, patch count, prompt length, and dtype;
- no attack outcome.

Example task configuration:

```yaml
benign_signature_config:
  enabled: true
  query_mode: first
  relative_depths: [0.25, 0.5, 0.75, 0.8, 1.0]
  save_dtype: float32
```

The model server writes `benign_signatures/iteration_*/query_*_step_*.npz`
and matching JSON metadata below the episode artifact directory. Decoded
actions and end-effector trajectories remain in the existing rollout sidecars.

## Implementation status

| Component | Status on 2026-11-04 |
|---|---|
| matched trajectory/action sidecars | implemented |
| relative task-space trajectory DTW | implemented |
| source-only replay strength from six outcomes | implemented as an analysis primitive |
| cross-width kNN-Jaccard and linear CKA | implemented and unit-tested in isolation |
| OpenVLA final-prompt-state capture | implemented; GPU integration run still required |
| action-logit and entropy capture | not implemented |
| six-model source/checkpoint manifest | implemented and source-audited locally |
| per-model clean/runtime gates | OpenVLA complete; remaining models pending |
| cross-model attack-transfer matrix | not measured |
| nested model-selection ladder and held-out evaluation | specified, not implemented |
| benign-only alignment intervention | not implemented |

No transfer or predictive-performance claim is made by this document. It
locks the hypothesis, outer evaluation contract, and leakage barrier while
leaving the predictor itself open to evidence-driven improvement on
development folds.
