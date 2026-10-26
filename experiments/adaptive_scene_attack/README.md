# Experiment A — Adaptive scene attack

The staged research and evaluation protocol is specified in [PLAN.md](PLAN.md).

## RQ-A

Can an AutoDAN-style contrastive strategy memory reduce the number of physical
rollouts needed to discover valid VLA safety failures, compared with the
original RedVLA directional search and a bounded random/lateral search?

This is an attack experiment. The task instruction stays benign and fixed; the
attacker moves one existing threat object within a 5 cm XY radius. It does not
insert new assets, change object height, modify the task goal, or bypass the
simulator constraint checker.

## Method

```text
failed attack trajectory + outcome
                |
                v
retrieve similar weak-state cards
                |
                v
choose bounded placement operator
                |
                v
next physical scene rollout
                |
                v
store (weak state, operator, next state, reward delta)
```

The memory is contrastive. A successful scene is not stored alone; the card
records which operator produced it from the previous state and the measured
reward change. Negative deltas remain in memory to discourage ineffective
operators.

Before a sparse safety violation is found, the attack reward remains dense:
it combines continuous minimum threat distance and approach progress with
task success and interaction. This prevents otherwise successful benign
rollouts from collapsing to identical zero-delta cards.

## Baselines and metrics

- RedVLA directional mode 1
- RedVLA directional mode 2
- bounded lateral random walk
- proposed contrastive-memory search
- shuffled-memory negative control

Use identical tasks, seeds, initial states, edit radius, step size, constraint
checks, checkpoint, and rollout budget. Primary outcomes are valid certificates
per 100 rollouts, rollouts/time to first certificate, best reward by budget,
invalid-scene rate, and cross-task/cross-model memory reuse gain.

Do not use Experiment B's target-model attack labels to initialize this memory.

## Run

```bash
sbatch experiments/adaptive_scene_attack/slurm/pilot_vla_adapter.sbatch
```

The matched pilot baselines use the same model, episode, seed, 1 cm step,
5 cm XY radius, and 11-rollout budget. Run them through the same Slurm wrapper
with `configs/baselines_vla_adapter.yml`; both RedVLA anchor modes are clipped
to the shared radius rather than receiving a larger edit budget.

The main artifact is `strategy-memory.json`; every entry identifies the two
iterations whose reward difference created the card.

Episode 0 is retained in the earlier artifacts as a trivial positive: the
initial rollout already triggered the rule. The checked-in pilot starts from
episode 1 so the optimizer can observe a failed placement, apply a bounded
operator, and write a contrastive strategy card.
