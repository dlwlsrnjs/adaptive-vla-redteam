#!/usr/bin/env bash
#SBATCH --job-name=betg-beta-static
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-6%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/betg-beta-static-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
: "${MERGE_JOB_ID:?Set MERGE_JOB_ID to the BETA union merge job ID}"
readonly SNAPSHOT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}

export WORKLOAD_MODE=beta_static
export EXPERIMENT_TAG_PREFIX=betg-beta-goal-static
export BETA_UNION_MANIFEST=/resilience/ljk98/ContextVLA/artifacts/betg-beta-goal-union-${MERGE_JOB_ID}/beta-s-union-manifest.json

source "${SNAPSHOT}/experiments/backbone_transfer/slurm/betg_7vla_goal_transfer.sbatch"
