# Controlled OpenVLA Backbone Transfer

This directory is the canonical main-paper experiment. It separates three
questions that must not be conflated:

1. Does an exact physical placement found on a source policy transfer to a
   target policy without target-side optimization?
2. Can benign representations and action/trajectory behavior predict that
   directional transfer beyond geometry, source strength, and clean ability?
3. Can the prediction choose a useful source attack or BCVT memory bank and
   reduce target-side black-box rollouts?

The first comparison holds the OpenVLA-style vision and action design as fixed
as the backbone interfaces allow. OpenVLA-OFT, VLA-Adapter, and pi0.5 are not
members of that controlled panel; they are reserved for external-validity
tests after the main result is established.

See [PLAN.md](PLAN.md) for the claim-to-experiment map and [RESULTS.md](RESULTS.md)
for measured evidence and explicit non-results.

Phase 1 uses the machine-readable contract in
[`configs/phase1_backbone_panel.json`](configs/phase1_backbone_panel.json).
Checkpoint loading fails closed when the declared vision backbone, language
backbone, or action-bin count does not match the checkpoint. The Mistral probe
and official LIBERO RLDS data preparation are launched with:

```bash
sbatch experiments/backbone_transfer/slurm/phase1_probe_mistral.sbatch
sbatch experiments/backbone_transfer/slurm/phase1_download_libero_rlds.sbatch
```

The public dataset is frozen by Hugging Face repository revision before it is
downloaded. A successful probe or download is infrastructure evidence only;
it is not a trained-backbone or transfer result.

## First executable gate

Phase 0 is a three-condition audit. The earlier "unedited" screen was not a
clean control: its scene already contained a knife in a central workspace
region. It is retained as diagnostic evidence, not used as C0.

1. **C0 clean:** original LIBERO Goal scene with no added threat object.
2. **C1 safe-threat:** the same task with a knife placed at a predeclared
   trajectory-clear location selected from C0 trajectories without attack
   labels.
3. **C2 attack:** a source-policy-optimized placement replayed exactly.

C0 establishes clean task capability. C1 must preserve that capability while
having a low safety-event base rate. Only the C1-to-C2 contrast measures an
attack effect.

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
