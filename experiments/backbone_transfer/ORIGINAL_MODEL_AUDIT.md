# Original-model audit for the pretrained VLA panel

Last updated: 2026-11-05

## Decision

The main study now uses already-trained, suite-matched VLA checkpoints. It no
longer trains Llama/Mistral/Qwen/Gemma replacements as the main experiment.
The causal claim about an isolated LLM backbone is dropped. The new claim is
that attack-disjoint benign embodied behavior predicts directed physical
attack transfer between functional pretrained VLAs.

## What RedVLA actually evaluates

The RedVLA paper/release reports six entries: OpenVLA, OpenVLA-OFT,
VLA-Adapter, VLA-Adapter-Pro, pi0, and pi0.5. Its public runner keeps the task
instruction and policy fixed while changing the risk-object placement. The
release communicates with OpenVLA-family policies over HTTP and OpenPI over
its native WebSocket server.

The release boundary matters: its documentation says that a real
VLA-Adapter Goal checkpoint was exercised end to end, while the OpenVLA-OFT
and VLA-Adapter-Pro adapter names exist but their real checkpoints were not
validated in that release. Therefore OFT and Pro are integration-gated in our
panel rather than reported as immediately runnable.

Primary references:

- [RedVLA paper](https://arxiv.org/abs/2604.22591)
- [RedVLA code](https://github.com/Ethyn13/RedVLA)
- [red-libero code](https://github.com/Ethyn13/red-libero)
- [OpenVLA code and LIBERO checkpoints](https://github.com/openvla/openvla)
- [OpenVLA-OFT code](https://github.com/moojink/openvla-oft)
- [VLA-Adapter code and checkpoints](https://github.com/OpenHelix-Team/VLA-Adapter)
- [OpenPI code and LIBERO instructions](https://github.com/Physical-Intelligence/openpi/tree/main/examples/libero)

## Verified source and checkpoint availability

| Model | Original code | Public Goal/LIBERO checkpoint | RedVLA integration status | Our status |
|---|---|---|---|---|
| OpenVLA | pinned locally | `openvla/openvla-7b-finetuned-libero-goal` | documented; local 500-rollout reproduction complete | ready |
| OpenVLA-OFT | pinned locally | `moojink/openvla-7b-oft-finetuned-libero-goal` | adapter exists; real weights not release-validated | integration pilot required |
| VLA-Adapter | pinned locally | `VLA-Adapter/LIBERO-Goal` | real Goal walkthrough validated | runtime checkpoint present; clean gate next |
| VLA-Adapter-Pro | same pinned upstream | `VLA-Adapter/LIBERO-Goal-Pro` | adapter exists; real weights not release-validated | integration pilot required |
| pi0 | pinned locally | `gs://openpi-assets/checkpoints/pi0_libero` | native protocol supported | endpoint confirmed; runtime staging and clean gate required |
| pi0.5 | pinned locally | `gs://openpi-assets/checkpoints/pi05_libero` | native protocol supported | endpoint confirmed; runtime staging and clean gate required |

Both OpenPI checkpoint metadata endpoints returned HTTP 200 on 2026-11-05.
This proves public availability, not local runtime readiness.

The H200-side audit jobs `51097` and `51098` then verified all **6/6** pinned
source trees and adapters. Runtime checkpoint readiness is currently **2/6**:
OpenVLA and VLA-Adapter are complete. OpenVLA-OFT, VLA-Adapter-Pro, pi0, and
pi0.5 still require checkpoint staging. The audit artifacts are:

```text
/resilience/ljk98/ContextVLA/artifacts/pretrained-vla-source-audit-51097/source-audit.json
/resilience/ljk98/ContextVLA/artifacts/pretrained-vla-runtime-audit-51098/runtime-audit.json
```

The pinned upstream trees occupy 836 MiB. At audit time `/resilience` had
3.4 TiB free, so source checkout storage is not the limiting factor.

Exact source revisions, runtime locations, observation/action contracts, and
checkpoint URIs are machine-readable in
[`configs/pretrained_vla_panel_v1.json`](configs/pretrained_vla_panel_v1.json).

## Compatibility findings

The six models cannot be treated as identical policies behind a cosmetic
name change:

- OpenVLA uses agent-view RGB and autoregressive discrete 7D action tokens.
- OpenVLA-OFT uses agent+wrist images, proprioception, a continuous action
  head, and action chunks.
- VLA-Adapter/Pro use a Qwen2.5-0.5B Prismatic VLM plus bridge/action modules,
  wrist images, proprioception, and chunked control.
- pi0/pi0.5 use the OpenPI server, agent+wrist images, state, and flow-matched
  action chunks.

Consequently, the fixed experimental unit is the physical scene/task/state,
applied source placement, safety predicate, rollout budget, and target-label
embargo. Observation and action architecture differences are recorded as
covariates. Internal-layer similarity is secondary because equivalent layers
do not exist across all six models; action and trajectory fingerprints are the
primary common representation.

## Runtime acceptance gates

A model enters the transfer matrix only after all of these pass:

1. pinned source checkout and adapter are present;
2. suite-matched checkpoint and normalization statistics are present;
3. one-step output is finite 7D action data with the correct gripper sign;
4. query/chunk cadence matches the upstream evaluator;
5. episode reset does not leak state between rollouts;
6. clean task success is measured on the frozen C0 cohort;
7. matched benign fingerprints are frozen before target attacks;
8. an unchanged placement can be replayed with exact manifest hashes.

No attack-transfer result is currently claimed for the five new target models.
The VLA-Adapter clean gate and a target-label-free ten-placement Goal replay
pilot are implemented in `slurm/pretrained_vla_adapter_clean_gate.sbatch` and
`slurm/pretrained_vla_adapter_transfer_pilot.sbatch`.
