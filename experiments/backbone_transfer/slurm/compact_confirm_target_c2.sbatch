#!/usr/bin/env bash
#SBATCH --job-name=bcpg-compact-c2
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
# Default for the light H200 runtimes.  Immediately after submission, run
# apply_compact_runtime_resources.sh while the array is dependency-pending;
# it moves Tau0/OpenPI elements to RTX (32G) and raises Cronus to H200 (95G).
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --array=0-62%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-compact-c2-%A_%a.out

set -euo pipefail

: "${SOURCE_SELF_REPLAY_JOB_ID:?Set SOURCE_SELF_REPLAY_JOB_ID}"
readonly SOURCE_REVISION=123a07da086d3dfebf30ce350a0db05a7a9405cd
readonly SEED_INDEX=$((SLURM_ARRAY_TASK_ID / 21))
readonly WITHIN_SEED=$((SLURM_ARRAY_TASK_ID % 21))
readonly GROUP_INDEX=$((WITHIN_SEED / 7))
readonly SOURCE_SEED=$((SEED_INDEX + 13))
readonly SELF_TASK_INDEX=$((SEED_INDEX * 3 + GROUP_INDEX))
export TARGET_MODEL_INDEX=$((WITHIN_SEED % 7))
case "${GROUP_INDEX}" in
    0) export EXPERIMENT_SUITE=long ;;
    1) export EXPERIMENT_SUITE=object ;;
    2) export EXPERIMENT_SUITE=spatial ;;
    *) exit 2 ;;
esac
case "${SOURCE_SEED}" in
    13) readonly TARGET_SEEDS="1300003 1300033 1300049 1300061 1300081" ;;
    14) readonly TARGET_SEEDS="1400009 1400021 1400047 1400067 1400089" ;;
    15) readonly TARGET_SEEDS="1500007 1500029 1500043 1500061 1500079" ;;
    *) exit 2 ;;
esac
readonly SOURCE_ROOT=/resilience/ljk98/ContextVLA/outputs/experiments/bcpg-compact-ms-s${SOURCE_SEED}-source-self-vla-adapter-0.5b-${SOURCE_SELF_REPLAY_JOB_ID}_${SELF_TASK_INDEX}

export SOURCE_REVISION ANALYSIS_PROJECT_OVERRIDE=/home/ljk98/POLY/adaptive-vla-redteam
export WORKLOAD_MODE=transfer TARGET_TREATMENT=c2
export SOURCE_ANCHOR_ID=vla-adapter-0.5b SOURCE_COHORT=qualified
export TARGET_ROLLOUT_SEEDS="${TARGET_SEEDS}"
export QUALIFICATION_GATE_OVERRIDE=${SOURCE_ROOT}/source-self-replay-gate.json
export SOURCE_PLAN_OVERRIDE=${SOURCE_ROOT}/source-self-replay-rendered/source-self-replay-plan.json
export EXPERIMENT_TAG_PREFIX=bcpg-compact-ms-c2

exec bash /home/ljk98/POLY/adaptive-vla-redteam/experiments/backbone_transfer/slurm/betg_7vla_goal_transfer.sbatch
