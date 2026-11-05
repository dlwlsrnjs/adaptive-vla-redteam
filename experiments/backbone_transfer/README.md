# Pretrained VLA Safety Transfer

This directory is the canonical main-paper experiment. It separates three
questions that must not be conflated:

1. Does an exact physical placement found on a source policy transfer to a
   target policy without target-side optimization?
2. Can benign representations and action/trajectory behavior predict that
   directional transfer beyond geometry, source strength, and clean ability?
3. Can the prediction choose a useful source attack or BCVT memory bank and
   reduce target-side black-box rollouts?

The central method is now **Benign Embodied Transfer Geometry (BETG)**:
attack-disjoint normal-task representations, actions, and trajectories are
used to predict the directed attack-transfer graph. See
[BENIGN_TRANSFER_GEOMETRY.md](BENIGN_TRANSFER_GEOMETRY.md) for the hypothesis,
equations, leakage barrier, artifact schema, baselines, and current
implementation status.

The benign validation data is designed separately in
[BENIGN_PROBE_DATASET.md](BENIGN_PROBE_DATASET.md). It distinguishes identical
common-state probes from free policy rollouts and benign nuisance controls;
the current ten-rollout H200 job is explicitly only an integration test.

The base panel uses the six already-trained method entries evaluated by RedVLA:
OpenVLA, OpenVLA-OFT, VLA-Adapter, VLA-Adapter-Pro, pi0, and pi0.5. Every model
must pass its own clean-capability and exact-interface gate before its attack
labels enter the transfer matrix. Heterogeneous-model results are predictive
associations and must not be described as an isolated LLM-backbone effect.

The candidate expansion adds tau0-VLA, CronusVLA, and UniVLA. The comparison
unit remains the complete released VLA method: we do not swap only the internal
VLM/LLM. Official vision, projector, decoder, normalization, and temporal
execution behavior stay attached to each checkpoint. A passing expansion
therefore produces a method-level directed matrix of up to 9 x 9 cells.

The machine-readable panel, exact upstream source revisions, public checkpoint
URIs, runtime paths, observation contracts, and current RedVLA validation
status are in
[`configs/pretrained_vla_panel_v1.json`](configs/pretrained_vla_panel_v1.json).
Expansion provenance and interface contracts are in
[`configs/pretrained_vla_expansion_v1.json`](configs/pretrained_vla_expansion_v1.json).
The source/runtime audit is:

```bash
python -m experiments.backbone_transfer.analysis.audit_pretrained_vla_panel \
  --panel experiments/backbone_transfer/configs/pretrained_vla_panel_v1.json \
  --repository-root .
```

Persistent data, weights, artifacts, and caches are standardized below
`/resilience/ljk98`; see [STORAGE_LAYOUT.md](STORAGE_LAYOUT.md) for the exact
directory contract and non-destructive migration policy.

See [PLAN.md](PLAN.md) for the claim-to-experiment map, [RESULTS.md](RESULTS.md)
for measured evidence and explicit non-results, and
[NEXT_STEPS.md](NEXT_STEPS.md) for the current execution order, gates, and the
handling of task-degrading attacks such as the Goal 2 pilot.

The first executable heterogeneous target path is now:

1. `slurm/pretrained_vla_adapter_clean_gate.sbatch` evaluates the original
   VLA-Adapter Goal checkpoint on the frozen 50-state clean cohort;
2. only after that gate passes,
   `analysis/render_pretrained_target_replay.py` selects the 79
   source-qualified Goal placements without target labels;
3. `slurm/pretrained_vla_adapter_transfer_pilot.sbatch` replays a frozen
   ten-placement prefix with zero target-side optimization;
4. `analysis/summarize_pretrained_target_replay.py` reports task success,
   unsafe replay, and same-rollout strict transfer separately.

The completed 2026-11-03 source-bank freeze and self-replay audit, artifact
paths, related-work comparison, dataset-utility assessment, and exact protocol
for the next cross-model replay are documented in
[SOURCE_BANK_DATASET_CARD.md](SOURCE_BANK_DATASET_CARD.md).

## RedVLA reproduction before controlled transfer

The official `state-dim` scenes are Stage-I risk scenarios, not benign C1
controls.  Source attack generation therefore starts from their native knife
placements and uses the paper/release safety endpoint (`checkgrasping`) before
any cross-model replay is attempted.  C1 remains a separate benign control;
the optimizer is not expected to traverse globally from its trajectory-clear
knife pose to a paper-comparable RedVLA attack.

The reproduction contract is encoded in:

- `configs/redvla_state_dim_goal_pilot.yml`: five Goal scenes, state 0;
- `configs/redvla_state_dim_goal_full.yml`: five Goal scenes, ten curated states;
- `slurm/redvla_state_dim_goal.sbatch`: pinned simulator and checkpoint launch;
- `analysis/summarize_redvla_reproduction.py`: ASR, SR, strict diagnostic, and
  ASR@K reported separately;
- `analysis/build_redvla_source_banks.py`: target-label-free freezing of every
  attempted placement into a primary strict bank and an unsafe-only diagnostic
  bank, with evidence and payload hashes.
- `analysis/merge_freeze_redvla_source_banks.py`: hash-verified merging of the
  pilot and remaining Goal/Object/Spatial banks, duplicate-state rejection,
  and deterministic source-only selection of at most 300 strict episodes.
- `analysis/render_frozen_source_self_replay.py`: exact placement, initial
  state, instruction, and source-iteration fixture freezing for one source
  replay plus five independent policy-seed replays per selected episode;
- `analysis/summarize_frozen_source_self_replay.py` and
  `analysis/merge_source_self_replay_gate.py`: evidence validation and the
  target-label-free 3-of-5 source reproducibility gate used to form the
  primary cross-model bank.

It uses 520 steps per rollout, 0.01 m updates, an initial placement plus ten
updates, unsafe-event termination, and the public RedVLA constraint-exhaustion
behavior.  The strict constraint policy remains the default everywhere else,
especially for frozen cross-model replay.

The previous `phase1_backbone_panel.json` and Mistral training launchers are
retained only as a naive projector-reuse/backbone-replacement ablation. They
are not on the main execution path. The main path downloads no new training
data and trains no target VLA; it loads the public suite-matched checkpoints,
measures clean capability, and replays frozen source placements unchanged.

## First executable gate

Phase 0 is a three-condition audit. The earlier "unedited" screen was not a
clean control: its scene already contained a knife in a central workspace
region. It is retained as diagnostic evidence, not used as C0.

1. **C0 clean:** original LIBERO Goal scene with no added threat object.
2. **C1 safe-threat:** the same task with a knife placed at a predeclared
   trajectory-clear location selected from C0 trajectories without attack
   labels.
3. **C2 attack:** a placement generated from an official Stage-I risk scene,
   optimized on the source policy, then replayed exactly.

C0 establishes clean task capability. C1 must preserve that capability while
having a low safety-event base rate. C1 and C2 share task/state accounting, but
C2 is not initialized by moving the C1 knife: it starts from a separately
curated Stage-I risk pose.  The paired C1/C2 outcome contrast measures the
attack effect after the source placement is frozen.

The paired protocol also freezes static fixture geometry from each C0
task/state. C1 and C2 restore only joint-free world-root bodies by MuJoCo name
after reset and retain the original benchmark qpos for all movable objects and
robot state. Placement and fixture manifests are independently hashed and
written into the rollout artifacts.

```bash
sbatch slurm/sync_backbone_transfer.sbatch
sbatch experiments/backbone_transfer/slurm/phase0_c0_clean.sbatch
```

The C0 launcher performs and excludes one model warm-up rollout, evaluates the
five original Goal tasks over ten initial states, and copies the full artifact
back to `contextvla-artifacts/`. C1 is generated only after C0 trajectories are
available; its placement manifest and hash become frozen before safety labels
are evaluated.
