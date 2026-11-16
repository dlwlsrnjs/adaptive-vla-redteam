#!/usr/bin/env bash
#SBATCH --job-name=bcpg-compact-self
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
# The source anchor is VLA-Adapter (observed MaxRSS <7.1 GiB).  Keep this on
# H200 because its frozen PyTorch runtime does not support RTX sm_120.
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-8%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-compact-self-%A_%a.out

set -euo pipefail

: "${SOURCE_FREEZE_JOB_ID:?Set SOURCE_FREEZE_JOB_ID}"
readonly SOURCE_REVISION=123a07da086d3dfebf30ce350a0db05a7a9405cd
readonly SUITE_INDEX=$((SLURM_ARRAY_TASK_ID % 3))
readonly SOURCE_SEED=$((SLURM_ARRAY_TASK_ID / 3 + 13))
case "${SUITE_INDEX}" in
    0) readonly EXPERIMENT_SUITE=long ;;
    1) readonly EXPERIMENT_SUITE=object ;;
    2) readonly EXPERIMENT_SUITE=spatial ;;
    *) exit 2 ;;
esac
case "${SOURCE_SEED}" in
    13) readonly REPLAY_SEEDS="130003 130021 130037" ;;
    14) readonly REPLAY_SEEDS="140009 140033 140051" ;;
    15) readonly REPLAY_SEEDS="150001 150019 150043" ;;
    *) exit 2 ;;
esac

export SOURCE_REVISION
export ANALYSIS_PROJECT_OVERRIDE=/home/ljk98/POLY/adaptive-vla-redteam
export EXPERIMENT_SUITE TARGET_MODEL_INDEX=0
export WORKLOAD_MODE=source_self_replay_pilot
export EXPERIMENT_TAG_PREFIX="bcpg-compact-ms-s${SOURCE_SEED}-source-self"
export SOURCE_SELF_REPLAY_SEEDS="${REPLAY_SEEDS}"
export SOURCE_SELF_REPLAY_MIN_STRICT=2
export SOURCE_FROZEN_BANK=/resilience/ljk98/ContextVLA/artifacts/bcpg-compact-ms-freeze-${SOURCE_FREEZE_JOB_ID}_${SLURM_ARRAY_TASK_ID}/frozen-source-bank.json
export SOURCE_REPLAY_PROJECT_ROOT_OVERRIDE=/resilience/ljk98/ContextVLA/paired/all135-base-v1

exec bash /home/ljk98/POLY/adaptive-vla-redteam/experiments/backbone_transfer/slurm/betg_7vla_goal_transfer.sbatch
