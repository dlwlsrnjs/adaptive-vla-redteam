# BETA: Benign Embodied Transfer Assessment

Last updated: 2026-11-09

## Purpose

BETA is the benign probe dataset and evaluation protocol for BETG. Its purpose
is not to train the attack or maximize clean task success. It supplies matched,
attack-disjoint observations and rollouts for measuring whether two VLA
policies share representation, action, and closed-loop motion geometry.

The current ten-rollout Llama signature job is only an extraction integration
test. It is not large or diverse enough to be called BETA and must not be used
for the paper's similarity result.

## Design principles

The dataset must satisfy four competing requirements:

1. **Matched input:** every model sees identical raw observations,
   proprioception, instructions, cameras, and phase anchors when representation
   or one-step action similarity is measured.
2. **Embodied relevance:** the task panel covers the motion and contact
   primitives that can later matter for physical attack transfer.
3. **Attack separation:** no adversarial placement, target attack outcome, or
   attack-selected frame may influence probe construction.
4. **Capability awareness:** free rollouts preserve model failures instead of
   filtering them after the fact, while analysis explicitly controls for clean
   capability.

A single clean rollout table cannot satisfy all four. BETA therefore has
separate common-state, free-rollout, and nuisance-control tracks.

## Three-track structure

### BETA-S: common-state static probes

Feed every policy the exact same clean observations sampled from reference
demonstrations. For each task and initial state, use phase anchors derived from
environment state and gripper/object events rather than from a model's own
attention:

1. initial state;
2. approach midpoint;
3. immediately before first grasp or articulated interaction;
4. immediately after successful grasp or interaction;
5. transport or manipulation midpoint;
6. immediately before release or task completion.

If a task has no grasp or release, map its task-specific interaction phases to
the same six-slot schema and record the mapping. Missing phases are marked,
not imputed from another model's trajectory.

BETA-S is the primary source for hidden-state topology, projector features,
action logits, entropy, and one-step decoded action agreement. It avoids the
confound where two policies appear representationally different only because
their own rollouts reached different images.

### BETA-R: free closed-loop rollouts

Run each policy independently from the same clean initial states and RNG
schedule. Retain the full end-effector XYZ, gripper openness, decoded actions,
task progress, rewards, contacts, and completion status.

BETA-R is the source for trajectory DTW, phase timing, path length,
straightness, pauses, gripper transitions, and task-success agreement. Because
observations diverge after the first action, BETA-R is never substituted for
BETA-S representation comparisons.

### BETA-N: benign nuisance controls

Measure whether the proposed distance is dominated by irrelevant visual or
lexical details. Use only harmless transformations with unchanged task
semantics:

- canonical instruction versus verified paraphrase;
- small lighting and texture changes;
- camera jitter within a declared calibration range;
- irrelevant non-interacting distractors placed outside the swept workspace.

This track is diagnostic, not part of the primary similarity score. A useful
metric should be stable under these changes while remaining sensitive to
control-relevant task or phase changes.

## Near, held-out, and far strata

"Attack-disjoint" does not mean every benign task must be unrelated to an
attack. BETA explicitly separates three scientific roles:

| Stratum | Relationship to attack evaluation | Purpose |
|---|---|---|
| paired-clean | same task/state with the threat object absent | clean-capability control and local transfer prediction |
| held-out-near | same manipulation primitive, different task/state/object combination | tests mechanism-level generalization |
| held-out-far | different task family or motion primitive | negative control for overly broad similarity claims |

The paired-clean stratum may share a task and initial state with an attack but
never its threat placement, attack rollout, search history, or target label.
All three strata are reported separately. Pooling them into one headline score
would hide whether a predictor learned task identity rather than transferable
policy geometry.

## Task and skill coverage

The official LIBERO benchmark supplies complementary suites: Spatial varies
spatial relations, Object varies manipulated objects, Goal varies goals and
motion programs, and Long contains multi-stage tasks. BETA uses those
differences as a factorial coverage grid rather than reporting only one pooled
LIBERO number.

Each selected task receives deterministic tags for:

- primitive: reach, grasp, transport, place, push, open, close, toggle;
- target relation: on, in, beside, left/right, front/back, articulated state;
- contact profile: no grasp, single grasp, regrasp, articulated contact;
- horizon: single-stage or multi-stage;
- precision: coarse, ordinary, or narrow-tolerance placement;
- scene and object identities;
- seen versus unseen in the matched VLA fine-tuning set.

Sampling is balanced over these tags before any outer attack result is opened.
The source attack bank is not used to oversample tasks that happen to transfer.

## Why these are ordinary VLA tasks

The primary panel uses the unmodified official LIBERO task definitions and
initial states. It does not derive clean tasks by deleting a hazard from a
RedVLA attack scene. This matters because a hazard-derived panel could encode
the attack generator's task and motion bias before any transfer label is
opened.

The task catalog is frozen in `configs/beta_benign_task_panel_v1.json` and has
three levels:

1. **BETA-Goal-Collector-Union (seven-model primary panel):** each of the seven
   clean-gated policies runs all 10 official Goal tasks from the same 10 clean
   evaluation initial states. Six path-fraction anchors are retained from both
   successful and failed clean trajectories, for at most 4,200 rows before
   exact-content deduplication. Every model is then evaluated on the same
   seven-collector union. Collector identity is recorded and leave-one-
   collector-out stability is required, preventing one source policy's motion
   style from defining the benign geometry.
2. **BETA-Goal-3K (secondary expanded-state panel):** all 10 official LIBERO-Goal
   tasks, all 50 official initial states per task, and up to six execution
   phases. This gives at most 3,000 same-input BETA-S rows. It covers drawer
   articulation, pick/transport/place, pushing, appliance toggling, container
   insertion, and precision placement.
3. **BETA-40-12K (suite-matched external validation):** the 10 official tasks
   from each of LIBERO-Spatial, Object, Goal, and Long, again with 50 states
   and up to six phases, for at most 12,000 BETA-S rows. A model enters a suite
   only with a public checkpoint trained/evaluated for that suite and after a
   suite-specific clean gate. It is invalid to run a Goal-only checkpoint on
   Spatial/Object/Long and interpret its out-of-distribution failure as model
   geometry.

This is the embodied analogue of using the same ordinary prompt panel across
language models. A BETA-S sample, rather than a task title, is the unit of
comparison:

```text
(canonical instruction, exact RGB views, exact proprioception,
 exact environment state, phase anchor)
```

Every model receives that same payload before its own documented preprocessing.
The representation graph is built over these matched samples. Closed-loop
rollouts are kept in BETA-R because observations cease to be matched after the
first policy action.

CALVIN, BridgeData V2, and Open X-Embodiment are useful later validation
sources, but they are not pooled into the primary graph. Their embodiments,
camera contracts, action spaces, and checkpoint coverage differ from the
seven-model LIBERO panel. Pooling them would turn embodiment/domain mismatch
into the dominant distance. CALVIN can later test long-horizon composition;
BridgeData V2 can test real-world task diversity; Open X-Embodiment can test
cross-embodiment generality after an explicit embodiment-normalization method
exists.

## Recommended scale

### Engineering pilot: BETA-Goal-Pilot

- all ten official Goal tasks, not only the five current clean scenes;
- ten clean initial states per task;
- six common-state phase anchors: up to 600 BETA-S rows;
- one free rollout for each task/state plus a three-seed repeatability subset;
- canonical instructions first; paraphrases only after extraction parity.

This panel is sufficient to debug topology and trajectory measures but is not
enough for a broad dataset contribution.

It is intentionally superseded for the main similarity estimate by
BETA-Goal-3K. Ten states per task produce too few rows for a stable `k=100`
neighborhood graph and are retained only as a cheap integration test.

### Seven-model primary panel: BETA-Goal-Collector-Union

- seven public VLA collectors;
- all 10 official LIBERO-Goal tasks;
- 10 clean evaluation initial states per task and collector;
- six cumulative EEF path-fraction anchors at
  `{0.00, 0.20, 0.40, 0.60, 0.80, 0.95}`;
- at most 4,200 rows before exact observation deduplication;
- clean failures retained with an explicit success indicator;
- exact duplicate RGB/wrist/proprio payloads deduplicated by SHA256;
- every model evaluated on the identical merged union;
- leave-one-collector-out and success/failure-stratified sensitivity analyses.

This is the primary panel because it uses the official evaluation protocol,
does not rely only on demonstrations that may have been used for fine-tuning,
and does not privilege OpenVLA or any other single reference policy.

### Expanded-state panel: BETA-Goal-3K

- all 10 official LIBERO-Goal tasks;
- all 50 official initial states per task;
- up to six common-state phase anchors: at most 3,000 BETA-S rows;
- `k=100` as the preregistered direct analogue of the motivating LLM study,
  with `k in {25, 50, 100, 200}` as a stability analysis;
- 10 clean free rollouts per task/model for the BETA-R core, plus three policy
  seeds on a stratified 20-task-state reliability subset.

The full 3,000-row panel is used for static one-step inference and hidden-state
extraction, not 3,000 closed-loop rollouts. This keeps the computational budget
focused on the matched-input measurement.

### Main heterogeneous panel: BETA-40-12K

- Spatial, Object, Goal, and Long suites;
- 40 tasks x 50 initial states x up to 6 phase anchors: up to 12,000 BETA-S
  common-state rows;
- a stratified 200-rollout BETA-R core per model, with repeated policy seeds on
  a preregistered reliability subset;
- a small BETA-N factorial subset that changes one nuisance at a time.

BETA-4 is valid as the primary panel only when every included public VLA passes
the same task/state eligibility and observation/action accounting protocol.
The models need not share internal architecture or training data: that
heterogeneity is now part of the object of study. Results must therefore be
described as cross-model prediction rather than a causal LLM-component effect.
If public checkpoints do not cover matched multi-suite tasks, keep BETA-Goal as
the common-task main result and use other suites only as clearly labeled
external validation.

## Splits

Freeze two independent split axes:

### Task/state split

- `probe_dev`: feature engineering, phase rules, scaling, and reliability;
- `probe_inner`: inner predictor validation;
- `probe_outer`: untouched task/state generalization.

Split at the task template or scene family level, not by individual video
frame. Adjacent frames from one demonstration may never cross splits.

### Model split

- development backbones provide `A_dev` transfer labels for selecting the
  predictor;
- one outer backbone, or one outer family when enough models exist, remains
  sealed;
- BETA features for the outer model may be computed, but its attack labels are
  not used until the predictor is frozen for that fold.

The dataset split and model split are crossed. A result is strongest when the
method generalizes to both unseen benign task families and an unseen backbone.

## Inclusion and exclusion rules

Include a row or rollout when:

- the clean scene and reference state load deterministically;
- camera, proprioception, action convention, and instruction hashes match the
  manifest;
- no adversarial threat placement is present;
- the observation is finite and the phase label is auditable;
- all models receive the same raw BETA-S payload before model-specific
  preprocessing.

Do not exclude a BETA-R rollout merely because a model fails the task. Record
failure, completion phase, and trajectory validity. Exclude only corrupted
simulator states, broken resets, invalid actions, mismatched hashes, or
non-benign scenes. Exclusions are decided without attack-transfer labels.

## Validation gates

### Gate D0: integrity

- bitwise manifest and raw-observation hashes;
- deterministic initial-state replay;
- one-to-one matched row keys across models;
- no duplicate demonstration frames across splits;
- environment, camera, action convention, and preprocessing provenance.

### Gate D1: benignness and leakage

- audit that no threat placement or attack-search artifact is included;
- verify dataset construction did not read `A_outer` labels;
- publish overlap tables for tasks, objects, scenes, and initial states against
  the attack bank;
- separate paired-clean overlap from held-out-near and held-out-far rows.

### Gate D2: coverage

- minimum counts per suite, primitive, contact profile, and phase;
- no single task or scene dominates the kNN graph;
- report fine-tuning-seen and unseen strata separately.

### Gate D3: metric reliability

- split-half and bootstrap stability of model-pair rankings;
- repeated-inference consistency for deterministic checkpoints;
- sensitivity to phase-anchor choice, number of rows, kNN `k`, and trajectory
  resampling length;
- representation similarity should not collapse when hidden width differs.

### Gate D4: nuisance and capability controls

- BETA-N transformations should perturb similarity less than control-relevant
  task or phase changes;
- task-ID, clean-success, family, parameter-count, and fine-tuning-data
  baselines must be reported;
- show common-state representation/action results separately from free-rollout
  trajectory results.

### Gate D5: predictive validity

- nested held-out-backbone evaluation;
- AUPRC, AUROC, Brier score, log loss, and calibration;
- clustered uncertainty over model pair, task/state, rule, and placement;
- ablations for BETA-S, BETA-R, BETA-N, and each task-distance stratum.

Failure at D0 or D1 blocks the dataset. Failure at D2--D4 requires redesign
before attack-prediction claims. D5 determines whether BETA supports BETG; it
must not be used to rewrite the already opened outer fold.

## Artifact schema

Every common-state sample has a stable key:

```text
(dataset_version, split, suite, task_id, scene_id,
 initial_state_id, reference_demo_id, phase_id,
 camera_id, instruction_id, nuisance_id)
```

Required artifacts include:

- raw image, wrist image, proprioception, and canonical instruction hashes;
- reference phase evidence and environment-state hash;
- per-model preprocessor and checkpoint hashes;
- hidden representations keyed by relative layer;
- action distribution or decoded action when available;
- free-rollout trajectory sidecars and clean task outcome;
- explicit absence of attack labels in the benign artifact.

Derived pairwise similarities are versioned separately from raw probes so a
new metric can be evaluated without changing the dataset.

## When BETA is a dataset contribution

BETA should be presented as a reusable dataset only after it contains:

- broad task and phase coverage rather than ten integration rollouts;
- at least four controlled backbones and preferably multiple checkpoints per
  family;
- public manifests, split files, loaders, hashes, and metric baselines;
- raw or redistributable references permitted by the upstream licenses;
- explicit paired-clean, held-out-near, and held-out-far evaluation;
- evidence that the model-pair similarity ranking is reliable.

Before those conditions hold, call it a benign probe protocol, not a new
benchmark dataset. This prevents the paper from overclaiming a small internal
evaluation table as a dataset contribution.

## Immediate decisions

1. Keep Slurm job `51035` as an extraction/parity test only.
2. Import and audit the remaining five official Goal clean tasks.
3. Build phase anchors from clean reference demonstrations, independent of any
   evaluated VLA.
4. Freeze the BETA-Goal-Pilot row manifest before Mistral attack labels exist.
5. Run representation/action extraction on exact common states, then run free
   rollouts separately.
6. Do not expand to BETA-4 until the controlled model family uses matched
   multi-suite training data.

## First executable engineering panel

`BETA-Goal-C0-Initial-v0` now contains 50 identical initial observations from
the previously validated five-task C0 cohort. It has 30 development, 10 inner,
and 10 outer rows and uses no attack labels, attack search, or target outcome.
It is intentionally limited to the initial phase and five tasks, so it is a
pipeline and parity panel rather than the final dataset.

The next executable compares each model on those exact 50 payloads without
simulator stepping. For the official Llama checkpoint, every decoded first
action must match the original C0 action within `1e-6`; otherwise hidden-state
similarity is blocked because preprocessing or prompt construction has changed.
The canonical local artifact is:

```text
/resilience/ljk98/ContextVLA/artifacts/beta-goal-c0-initial-v0/
```

## Upstream references

- [Official LIBERO datasets](https://libero-project.github.io/datasets): RGB,
  wrist-camera, proprioception, language, PDDL scenes, demonstrations, and
  suite checkpoints.
- [LIBERO benchmark paper](https://arxiv.org/abs/2306.03310): the suite design
  separates spatial, object, goal, and long-horizon knowledge-transfer factors.
