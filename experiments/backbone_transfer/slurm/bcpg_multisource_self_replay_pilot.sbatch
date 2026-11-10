#!/usr/bin/env bash
#SBATCH --job-name=bcpg-src-self
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --array=0,5%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-src-self-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
: "${SOURCE_FREEZE_JOB_ID:?Set SOURCE_FREEZE_JOB_ID to the freeze array job}"

case "${SLURM_ARRAY_TASK_ID}" in
    0) readonly MODEL_ID=vla-adapter-0.5b ;;
    5) readonly MODEL_ID=pi0-libero ;;
    *) exit 2 ;;
esac

export WORKLOAD_MODE=source_self_replay_pilot
export EXPERIMENT_TAG_PREFIX=bcpg-multisource-self-replay
export SOURCE_FROZEN_BANK=/resilience/ljk98/ContextVLA/artifacts/bcpg-multisource-freeze-${MODEL_ID}-${SOURCE_FREEZE_JOB_ID}_${SLURM_ARRAY_TASK_ID}/frozen-source-bank.json

exec bash /resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}/experiments/backbone_transfer/slurm/betg_7vla_goal_transfer.sbatch
