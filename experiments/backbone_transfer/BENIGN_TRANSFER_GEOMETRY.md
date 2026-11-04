# Benign Embodied Transfer Geometry (BETG)

Last updated: 2026-11-04

## Central paper claim

The paper will test whether an attack-disjoint panel of ordinary robot tasks
reveals a shared embodied geometry between VLA policies, and whether that
geometry predicts zero-shot transfer of physical safety failures.

The central question is:

> When two controlled OpenVLA-style policies organize the same benign scenes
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
transfer from attack-disjoint benign behavior**, under a controlled
OpenVLA-style backbone panel. A literature search must still be completed
before using a "first" claim.

## Controlled scope

The main panel keeps the OpenVLA-style DINOv2 + SigLIP vision path, projector
topology, 7D action semantics, action-bin count, embodiment, data order,
optimization budget, and evaluation protocol fixed as far as backbone
interfaces allow. The language backbone changes among Llama, Mistral, Qwen,
and Gemma-style variants.

OpenVLA-OFT, VLA-Adapter, and pi0.5 belong only in a later external-validity
panel. They cannot establish an LLM-backbone effect because their action heads,
training, or overall policy architectures also differ.

## Data partitions and leakage barrier

Use three disjoint scene/state partitions:

- `B_train`: benign tasks used to fit normalization and a transfer predictor;
- `B_test`: benign tasks used to compute held-out pairwise features;
- `A_test`: frozen physical attack placements and target outcomes.

No target attack outcome may affect benign task selection, layer choice,
similarity hyperparameters, source-bank membership, or predictor tuning. The
qualified 212-placement source bank remains frozen before target labels are
opened.

Every benign row must use the same `(suite, task, initial_state, camera,
query_index)` key for every model. Failed clean tasks are retained with an
explicit clean-capability indicator; they are not silently removed after
observing attacks.

## Benign feature construction

### 1. Representation topology

For model `i`, relative decoder depth `omega`, and `N` matched benign rows,
store final-prompt-token states:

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

The primary `k` is fixed before target labels are read and must be smaller than
the benign panel. Linear CKA is a secondary representation baseline. The
existing implementation supports different hidden widths for both measures.

### 2. Benign trajectory geometry

For each matched clean rollout, resample end-effector XYZ and gripper openness
to a common phase length. Use the repository's relative task-space DTW:

```text
S_traj(i,j) = 1 - mean_b DTW(relative_trace_i,b, relative_trace_j,b)
```

Also report path length, straightness, pause fraction, first gripper-close
phase, number of closing transitions, and clean task-success agreement. DTW
and summary statistics are computed without safety or attack labels.

### 3. Benign action response

Record action-token or action-bin distributions when exposed by the policy,
decoded 7D actions, entropy, per-dimension agreement, gripper-transition
agreement, and action-chunk timing. The first implementation stores decoder
representations and the existing runner already stores decoded actions. Logit
and entropy capture remains an explicit implementation task.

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
attack signature, and target clean response. The preregistered hierarchical
logistic model is:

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

The main scientific test is not whether the full model fits the observed
matrix. It is whether benign features add held-out predictive value beyond
source strength, placement geometry, task/rule, and target clean capability.
Do not manually choose composite weights using target attack labels.

## Required baselines and evaluation

Compare:

1. source attack strength only;
2. placement geometry + task/rule only;
3. backbone family, parameter count, and clean capability;
4. representation topology only;
5. benign trajectory only;
6. benign action response only;
7. all controls without benign similarity;
8. BETG full model.

Primary generalization is leave-one-backbone-out. Leave-one-family-out becomes
meaningful only after at least two independently trained checkpoints per
family exist. Report AUROC, AUPRC, Brier score, log loss, calibration slope,
and paired improvements over the controls. Confidence intervals must cluster
by model pair, task/state, rule, and placement rather than treating rollout
seeds as independent model pairs.

With only Llama and Mistral, the study can demonstrate exact transfer but
cannot support a learned cross-model predictor. Four families are a minimum
pilot; a credible held-out-backbone result needs more independently trained
checkpoints or seeds per family.

## Causal extension

If the observational result passes, align a student toward a teacher using
only benign teacher trajectories and representations. Use an equal-step
control fine-tune with the original demonstrations and preserve clean task
success. Then test whether:

```text
Delta benign similarity > 0  predicts  Delta attack transfer > 0
```

This intervention is stronger evidence than correlation, but it is Phase 2.
It must not delay the two-backbone transfer gate or replace the held-out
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

1. establish clean-capable controlled backbone variants;
2. measure the exact directed transfer matrix;
3. introduce BETG using an attack-disjoint benign panel;
4. show held-out prediction beyond source strength and geometry;
5. use BETG for source selection under a rollout budget;
6. add benign-only alignment and heterogeneous-VLA external validation if the
   primary gates pass.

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
| clean-capable Mistral/Qwen/Gemma policies | not implemented |
| cross-backbone attack-transfer matrix | not measured |
| hierarchical predictor and held-out evaluation | not implemented |
| benign-only alignment intervention | not implemented |

No transfer or predictive-performance claim is made by this document. It
freezes the hypothesis, measurement contract, and leakage barrier before the
target attack labels exist.
