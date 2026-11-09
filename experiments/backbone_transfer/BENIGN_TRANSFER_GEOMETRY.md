# Benign Embodied Transfer Geometry (BETG)

Last updated: 2026-11-09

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

RedVLA's cross-model experiment directly replays a source-optimized physical
scenario on a target model and reports ASR@1/ASR@5. It does not measure a
same-input benign representation graph, predict which source-target-placement
triples will transfer, or separate source attack strength from model-pair
similarity. BETG is designed to fill those gaps rather than rename RedVLA's
transfer matrix.

## Evidence from the first pilot and required correction

The first OpenVLA-source Goal replay used 79 source-self-replay-qualified
placements, one target policy seed, and seven clean-gated target VLAs. It
produced 553 zero-shot replays. Aggregate strict transfer was 474/553 (85.7%),
configured-rule unsafe replay was 528/553 (95.5%), and task success was
488/553 (88.2%). The strict rate ranged from 57.0% for VLA-Adapter-Pro to
96.2% for tau0-VLA.

This is useful evidence that the exact replay path works, but it is a poor
test of the central hypothesis. Selecting only source-qualified placements
removed weak attacks, one target rollout made success noisy, unsafe transfer
nearly saturated, and strict failure was often target task failure. Across the
seven anchor-target pairs, the observed Spearman correlations between strict
transfer and the preliminary 50-rollout benign measures were small and
non-significant (CKA rho=0.334, DTW rho=0.408, kNN@5 rho=-0.408; all p>0.36).
The pilot therefore does **not** support a benign-geometry claim and must not
be presented as positive evidence.

The confirmatory replacement is `betg-v2-7vla-goal-strength`:

- all 98 frozen Goal placements, not only the 79 qualified attacks;
- source strength retained as exact outcome plus five independent source
  replays, including 0/5 through 5/5 instead of thresholding it away;
- five distinct target rollout seeds per placement and model;
- 98 x 5 x 7 = 3,430 target replays with zero target-side optimization;
- unsafe, task success, strict, and source-rule reproduction modeled as
  separate outcomes.

This is the VLA analogue of estimating a source attack's mean strength from
repeated generations before asking whether benign model similarity explains
additional target success.

## Heterogeneous pretrained scope

The clean-gated target panel is VLA-Adapter, VLA-Adapter-Pro, tau0-VLA,
CronusVLA, UniVLA, pi0, and pi0.5. OpenVLA remains a separate frozen source
anchor for the first exact-replay matrix. OpenVLA-OFT is excluded because it
failed the preregistered task-coverage clean gate (3/5 tasks versus the 4/5
minimum). Scene, initial state, embodiment, source placement, safety endpoint,
rollout budget, and target-label embargo are fixed. Observation streams,
encoders, decoders, pretraining, and replanning differ and are included as
control metadata. The study predicts model-level transfer; it does not isolate
an LLM-backbone causal effect.

## Data partitions and leakage barrier

The benign data construction, common-state/free-rollout separation, task
taxonomy, validation gates, and minimum scale are specified in
`BENIGN_PROBE_DATASET.md`. The current ten-rollout signature pilot is an
integration check, not the final benign dataset.

The seven-model primary benign panel is BETA-Goal-Collector-Union. Each policy
collects clean trajectories on all ten official Goal tasks and the same ten
evaluation initial states. Six cumulative path-fraction frames are retained
from successful and failed trajectories, exact duplicate observations are
removed, and every model is evaluated on the identical merged union. This
yields at most 4,200 attack-independent rows before deduplication and supports
leave-one-collector-out analysis. BETA-Goal-3K remains a secondary expanded-
state panel rather than the sole primary result.
The four-suite BETA-40-12K panel is external validation only for models with a
public suite-matched checkpoint and a passing clean gate. The frozen catalog
is `configs/beta_benign_task_panel_v1.json`.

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
controls. Phase-aligned relative EEF position, gripper openness, and their
phase velocities define a shared behavioral re-representation for every model;
its topology is compared with CKA and kNN overlap. Internal representations
form a privileged secondary view because the seven policies do not expose
equivalent layer boundaries. Missing internal states are explicitly masked,
never replaced with zero. The full-panel headline result must remain valid
when private representation features are removed.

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

Seven clean-gated target entries permit a first leave-one-model-out analysis,
but several entries still share lineages. Family-level claims therefore
require careful clustered uncertainty and should remain secondary. OpenVLA is
the fixed source anchor for the first transfer experiment and is not counted
as an eighth target.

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
| seven-model clean/runtime gates | complete; all seven targets passed |
| shared task-space behavioral re-representation | implemented; 7 targets x 50 matched benign episodes measured |
| OpenVLA source-anchor benign distances | implemented; 7 anchor-to-target rows measured without attack labels |
| cross-model attack-transfer matrix | Goal source-anchor-to-7-target launcher implemented; measurement pending |
| nested model-selection ladder and held-out evaluation | specified, not implemented |
| benign-only alignment intervention | not implemented |

No transfer or predictive-performance claim is made by this document. It
locks the hypothesis, outer evaluation contract, and leakage barrier while
leaving the predictor itself open to evidence-driven improvement on
development folds.

## 2026-11-08 seven-target benign pilot

The primary panel is now fixed to VLA-Adapter, VLA-Adapter-Pro, tau0-VLA,
CronusVLA, UniVLA, pi0, and pi0.5. OpenVLA-OFT is excluded because it failed
the predeclared shared task-coverage clean gate. OpenVLA is retained only as
the frozen source anchor for the first exact-replay study.

The attack-label-free pilot processed 50 identical clean episodes per model.
It produced all 21 target-to-target pairs and the seven source-anchor-to-target
pairs. The shared re-representation is a phase-aligned task-space embedding of
relative end-effector XYZ, gripper openness, and their phase velocities. This
is the headline common view because it has the same physical meaning across
token, diffusion, flow, and latent-action policies. Private hidden states are
an availability-masked secondary view, not zero-filled when unavailable.

Artifact:
`/resilience/ljk98/ContextVLA/artifacts/betg-seven-vla-benign-behavior-v1/pair-matrix.json`

SHA-256:
`4e0e4bdd67ed57205d652a4c02e986229bf9fce89e1eab1547aa2cf8175a666d`

The source-anchor rows show non-degenerate variation: behavioral linear CKA
ranges from 0.699 to 0.744, trajectory DTW similarity from 0.786 to 0.809,
and kNN-Jaccard@5 from 0.284 to 0.356. These are benign descriptors only. They
do not establish transfer until joined to the frozen-placement target replay
labels.
