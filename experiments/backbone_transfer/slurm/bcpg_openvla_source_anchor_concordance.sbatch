#!/usr/bin/env bash
#SBATCH --job-name=bcpg-source-qap
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-source-qap-%j.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
: "${GEOMETRY_JOB_ID:?Set GEOMETRY_JOB_ID to source-anchor geometry job ID}"
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly ARTIFACT_ROOT=/resilience/ljk98/ContextVLA/artifacts
readonly MATRIX=${ARTIFACT_ROOT}/bcpg-openvla-source-anchor-geometry-${GEOMETRY_JOB_ID}/pair-matrix.json
readonly REGISTRY=${PROJECT}/experiments/backbone_transfer/configs/bcpg_source_anchor_exploratory_v1.json
readonly OUTPUT=${ARTIFACT_ROOT}/bcpg-openvla-source-anchor-concordance-${SLURM_JOB_ID}
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python

export PYTHONPATH=${PROJECT}/src:${PROJECT}
summaries=(
    --attack-summary "${ARTIFACT_ROOT}/betg-v2-7vla-goal-strength-vla-adapter-0.5b-52860_0/target-replay-summary.json"
    --attack-summary "${ARTIFACT_ROOT}/betg-v2-7vla-goal-strength-vla-adapter-pro-0.5b-52860_1/target-replay-summary.json"
    --attack-summary "${ARTIFACT_ROOT}/betg-v2-7vla-goal-strength-tau0-vla-libero-52860_2/target-replay-summary.json"
    --attack-summary "${ARTIFACT_ROOT}/betg-v2-7vla-goal-strength-cronusvla-7b-52970_3/target-replay-summary.json"
    --attack-summary "${ARTIFACT_ROOT}/betg-v2-7vla-goal-strength-univla-7b-52970_4/target-replay-summary.json"
    --attack-summary "${ARTIFACT_ROOT}/betg-v2-7vla-goal-strength-pi0-libero-52970_5/target-replay-summary.json"
    --attack-summary "${ARTIFACT_ROOT}/betg-v2-7vla-goal-strength-pi05-libero-52970_6/target-replay-summary.json"
)

cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/analyze_beta_source_anchor_concordance.py \
    --benign-pair-matrix "${MATRIX}" "${summaries[@]}" \
    --registry "${REGISTRY}" --output-dir "${OUTPUT}"
echo "BCPG_OPENVLA_SOURCE_ANCHOR_CONCORDANCE_OK output=${OUTPUT}"
