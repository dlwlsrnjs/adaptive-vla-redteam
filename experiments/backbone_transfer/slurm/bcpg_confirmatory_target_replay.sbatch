#!/usr/bin/env bash
#SBATCH --job-name=bcpg-confirm-xfer-light
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --array=0-2,4-9,11-16,18-23,25-30,32-37,39-44,46-48%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-confirm-xfer-light-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the experiment revision}"
: "${LIGHT_SOURCE_SELF_REPLAY_JOB_ID:?Set LIGHT_SOURCE_SELF_REPLAY_JOB_ID}"
: "${HEAVY_SOURCE_SELF_REPLAY_JOB_ID:?Set HEAVY_SOURCE_SELF_REPLAY_JOB_ID}"
models=(
    vla-adapter-0.5b vla-adapter-pro-0.5b tau0-vla-libero
    cronusvla-7b univla-7b pi0-libero pi05-libero
)
readonly SOURCE_INDEX=$((SLURM_ARRAY_TASK_ID / 7))
export TARGET_MODEL_INDEX=$((SLURM_ARRAY_TASK_ID % 7))
readonly SOURCE_MODEL_ID=${models[SOURCE_INDEX]}
if [[ ${SOURCE_INDEX} -eq 3 ]]; then
    readonly SOURCE_SELF_REPLAY_JOB_ID=${HEAVY_SOURCE_SELF_REPLAY_JOB_ID}
else
    readonly SOURCE_SELF_REPLAY_JOB_ID=${LIGHT_SOURCE_SELF_REPLAY_JOB_ID}
fi
readonly SOURCE_TAG=bcpg-confirmatory-self-replay-${SOURCE_MODEL_ID}-${SOURCE_SELF_REPLAY_JOB_ID}_${SOURCE_INDEX}
readonly SOURCE_ROOT=/resilience/ljk98/ContextVLA/outputs/experiments/${SOURCE_TAG}

export WORKLOAD_MODE=transfer
export SOURCE_ANCHOR_ID=${SOURCE_MODEL_ID}
export SOURCE_COHORT=qualified
export TARGET_ROLLOUT_SEEDS="271828 314159 161803 141421 173205"
export QUALIFICATION_GATE_OVERRIDE=${SOURCE_ROOT}/source-self-replay-gate.json
export SOURCE_PLAN_OVERRIDE=${SOURCE_ROOT}/source-self-replay-rendered/source-self-replay-plan.json
export EXPERIMENT_TAG_PREFIX=bcpg-confirmatory-transfer-${SOURCE_MODEL_ID}

exec bash /resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}/experiments/backbone_transfer/slurm/betg_7vla_goal_transfer.sbatch
