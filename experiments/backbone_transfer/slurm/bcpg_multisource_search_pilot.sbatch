#!/usr/bin/env bash
#SBATCH --job-name=bcpg-src-pilot
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --array=0,5%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-src-pilot-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
export WORKLOAD_MODE=source_search_pilot
export EXPERIMENT_TAG_PREFIX=bcpg-multisource-search
export SOURCE_SEARCH_MAX_TASKS=5

exec bash /resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}/experiments/backbone_transfer/slurm/betg_7vla_goal_transfer.sbatch
