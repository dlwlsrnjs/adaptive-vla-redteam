#!/usr/bin/env bash
# Submit with: sbatch --export=ALL,SOURCE_REVISION=<sha> bcpg_beta_counterfactual_7vla.sbatch
#SBATCH --job-name=bcpg-beta-cf
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --array=0-6%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-beta-cf-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
export WORKLOAD_MODE=beta_counterfactual
export EXPERIMENT_TAG_PREFIX=bcpg-beta-counterfactual
export BETA_UNION_MANIFEST=/resilience/ljk98/ContextVLA/artifacts/betg-beta-goal-union-52972/beta-s-union-manifest.json
export BETA_STATIC_JOB_ID=52973
export BETA_COUNTERFACTUAL_SAMPLES_PER_GROUP=5

exec bash /resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}/experiments/backbone_transfer/slurm/betg_7vla_goal_transfer.sbatch
