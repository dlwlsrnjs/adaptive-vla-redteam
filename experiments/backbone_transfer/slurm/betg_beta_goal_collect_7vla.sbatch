#!/usr/bin/env bash
#SBATCH --job-name=betg-beta-collect
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-6%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/betg-beta-collect-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
readonly SNAPSHOT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}

export WORKLOAD_MODE=beta_collect
export BETA_TRIALS_PER_TASK=10
export EXPERIMENT_TAG_PREFIX=betg-beta-goal-collector

source "${SNAPSHOT}/experiments/backbone_transfer/slurm/betg_7vla_goal_transfer.sbatch"
