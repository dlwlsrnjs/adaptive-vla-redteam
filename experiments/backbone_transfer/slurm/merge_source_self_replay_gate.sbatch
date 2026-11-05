#!/usr/bin/env bash
#SBATCH --job-name=bt-src-gate
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/resilience/ljk98/ContextVLA/artifacts/bt-src-gate-%j.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
: "${SOURCE_ARRAY_JOB_ID:?Set SOURCE_ARRAY_JOB_ID to the source-search array}"
: "${GOAL_REPLAY_ARRAY_JOB_ID:?Set GOAL_REPLAY_ARRAY_JOB_ID}"
: "${OBJECT_REPLAY_ARRAY_JOB_ID:?Set OBJECT_REPLAY_ARRAY_JOB_ID}"
: "${SPATIAL_REPLAY_ARRAY_JOB_ID:?Set SPATIAL_REPLAY_ARRAY_JOB_ID}"
: "${REPLAY_GATE_TAG:?Set REPLAY_GATE_TAG for the merged artifact}"
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly ARTIFACTS=/resilience/ljk98/ContextVLA/artifacts
readonly ROOT=${ARTIFACTS}/redvla-source-combined-${SOURCE_ARRAY_JOB_ID}
readonly BANK=${ROOT}/redvla-source-bank-frozen-300.json
readonly OUTPUT=${ROOT}/redvla-source-bank-self-replay-gate-${REPLAY_GATE_TAG}.json

test "$(git -C "${PROJECT}" rev-parse HEAD)" = "${SOURCE_REVISION}"
cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/merge_source_self_replay_gate.py \
    --bank "${BANK}" \
    --summary "${ARTIFACTS}/redvla-source-self-replay-${GOAL_REPLAY_ARRAY_JOB_ID}_0-goal/source-self-replay-summary.json" \
    --summary "${ARTIFACTS}/redvla-source-self-replay-${OBJECT_REPLAY_ARRAY_JOB_ID}_1-object/source-self-replay-summary.json" \
    --summary "${ARTIFACTS}/redvla-source-self-replay-${SPATIAL_REPLAY_ARRAY_JOB_ID}_2-spatial/source-self-replay-summary.json" \
    --output "${OUTPUT}" | tee "${ROOT}/source-self-replay-gate-${REPLAY_GATE_TAG}-summary.json"
sha256sum "${OUTPUT}" >"${OUTPUT}.sha256"
echo "SOURCE_SELF_REPLAY_GATE_OK output=${OUTPUT}"
