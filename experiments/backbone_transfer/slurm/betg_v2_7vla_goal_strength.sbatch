#!/usr/bin/env bash
#SBATCH --job-name=betg-v2-strength
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-6%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/betg-v2-strength-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
readonly SNAPSHOT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}

# Use all 98 frozen Goal placements, including attacks that are weak under
# independent source replay. Five disjoint target seeds estimate a probability
# rather than a single-rollout maximum. No target labels or target optimization
# enter cohort selection.
export SOURCE_COHORT=frozen
export TARGET_ROLLOUT_SEEDS="271828 314159 161803 141421 173205"
export EXPERIMENT_TAG_PREFIX=betg-v2-7vla-goal-strength

source "${SNAPSHOT}/experiments/backbone_transfer/slurm/betg_7vla_goal_transfer.sbatch"
