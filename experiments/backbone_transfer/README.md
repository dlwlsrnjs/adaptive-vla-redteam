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

## First executable gate

Phase 0 runs the official Llama-2 OpenVLA checkpoint on every provided initial
state without moving the threat object. This is a predicate/base-rate audit,
not a transfer result and not a clean-LIBERO benchmark.

```bash
sbatch slurm/sync_backbone_transfer.sbatch
sbatch experiments/backbone_transfer/slurm/phase0_openvla_screen.sbatch
```

The launcher performs and excludes one model warm-up rollout, evaluates the
five provided Goal tasks over their ten available initial states, and copies
the full artifact back to `contextvla-artifacts/`.
