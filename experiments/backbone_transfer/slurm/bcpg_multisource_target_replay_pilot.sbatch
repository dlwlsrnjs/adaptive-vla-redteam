#!/usr/bin/env bash
#SBATCH --job-name=bcpg-src-xfer
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --array=0-13%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-src-xfer-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
: "${SOURCE_SELF_REPLAY_JOB_ID:?Set SOURCE_SELF_REPLAY_JOB_ID to the self-replay array job}"

readonly SOURCE_SLOT=$((SLURM_ARRAY_TASK_ID / 7))
export TARGET_MODEL_INDEX=$((SLURM_ARRAY_TASK_ID % 7))
case "${SOURCE_SLOT}" in
    0)
        readonly SOURCE_MODEL_ID=vla-adapter-0.5b
        readonly SOURCE_TASK_ID=0
        ;;
    1)
        readonly SOURCE_MODEL_ID=pi0-libero
        readonly SOURCE_TASK_ID=5
        ;;
    *) exit 2 ;;
esac

readonly SOURCE_TAG=bcpg-multisource-self-replay-${SOURCE_MODEL_ID}-${SOURCE_SELF_REPLAY_JOB_ID}_${SOURCE_TASK_ID}
readonly SOURCE_ROOT=/resilience/ljk98/ContextVLA/outputs/experiments/${SOURCE_TAG}
export WORKLOAD_MODE=transfer
export SOURCE_ANCHOR_ID=${SOURCE_MODEL_ID}
export SOURCE_COHORT=qualified
export TARGET_ROLLOUT_SEEDS="271828 314159 161803"
export QUALIFICATION_GATE_OVERRIDE=${SOURCE_ROOT}/source-self-replay-gate.json
export SOURCE_PLAN_OVERRIDE=${SOURCE_ROOT}/source-self-replay-rendered/source-self-replay-plan.json
export EXPERIMENT_TAG_PREFIX=bcpg-multisource-transfer-${SOURCE_MODEL_ID}

exec bash /resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}/experiments/backbone_transfer/slurm/betg_7vla_goal_transfer.sbatch
