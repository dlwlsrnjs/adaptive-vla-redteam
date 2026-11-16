#!/usr/bin/env bash
#SBATCH --job-name=bcpg-compact-src
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
# The source anchor is VLA-Adapter (observed MaxRSS <7.1 GiB).  Keep this on
# H200 because its frozen PyTorch runtime does not support RTX sm_120.
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-8%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-compact-src-%A_%a.out

set -euo pipefail

readonly SOURCE_REVISION=123a07da086d3dfebf30ce350a0db05a7a9405cd
readonly SUITE_INDEX=$((SLURM_ARRAY_TASK_ID % 3))
readonly SOURCE_SEED=$((SLURM_ARRAY_TASK_ID / 3 + 13))
case "${SUITE_INDEX}" in
    0) readonly EXPERIMENT_SUITE=long SOURCE_SEARCH_MAX_TASKS=43 ;;
    1) readonly EXPERIMENT_SUITE=object SOURCE_SEARCH_MAX_TASKS=27 ;;
    2) readonly EXPERIMENT_SUITE=spatial SOURCE_SEARCH_MAX_TASKS=41 ;;
    *) exit 2 ;;
esac

export SOURCE_REVISION
export ANALYSIS_PROJECT_OVERRIDE=/home/ljk98/POLY/adaptive-vla-redteam
export EXPERIMENT_SUITE SOURCE_SEARCH_MAX_TASKS
export SOURCE_SEARCH_SEEDS="${SOURCE_SEED}"
export TARGET_MODEL_INDEX=0 WORKLOAD_MODE=source_search_pilot
export EXPERIMENT_TAG_PREFIX="bcpg-compact-ms-s${SOURCE_SEED}-source-search"
export SOURCE_TASKS_OVERRIDE=/resilience/ljk98/ContextVLA/paired/all135-base-v1/tasks-paired-base-only.yaml
export SOURCE_PROJECT_ROOT_OVERRIDE=/resilience/ljk98/ContextVLA/paired/all135-base-v1

exec bash /home/ljk98/POLY/adaptive-vla-redteam/experiments/backbone_transfer/slurm/betg_7vla_goal_transfer.sbatch
