#!/usr/bin/env bash
#SBATCH --job-name=bcpg-confirm-self-light
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --array=0-2,4-6%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-confirm-self-light-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the experiment revision}"
: "${SOURCE_FREEZE_JOB_ID:?Set SOURCE_FREEZE_JOB_ID to the freeze array}"
models=(
    vla-adapter-0.5b vla-adapter-pro-0.5b tau0-vla-libero
    cronusvla-7b univla-7b pi0-libero pi05-libero
)
readonly MODEL_ID=${models[SLURM_ARRAY_TASK_ID]}

export WORKLOAD_MODE=source_self_replay_pilot
export EXPERIMENT_TAG_PREFIX=bcpg-confirmatory-self-replay
export SOURCE_SELF_REPLAY_SEEDS="104729 130363 155921 181081 206639"
export SOURCE_SELF_REPLAY_MIN_STRICT=1
export SOURCE_FROZEN_BANK=/resilience/ljk98/ContextVLA/artifacts/bcpg-confirmatory-freeze-${MODEL_ID}-${SOURCE_FREEZE_JOB_ID}_${SLURM_ARRAY_TASK_ID}/frozen-source-bank.json

exec bash /resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}/experiments/backbone_transfer/slurm/betg_7vla_goal_transfer.sbatch
