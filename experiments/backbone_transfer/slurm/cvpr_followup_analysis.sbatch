#!/usr/bin/env bash
#SBATCH --job-name=bcpg-cvpr-followup
#SBATCH --partition=all
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/home/ljk98/POLY/adaptive-vla-redteam/cluster_multiseed_confirmation/cvpr-followup-%j.out

set -euo pipefail

readonly PROJECT=/home/ljk98/POLY/adaptive-vla-redteam
readonly STORAGE=/resilience/ljk98
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly SOURCE=${PROJECT}/cluster_multiseed_confirmation/analysis-56231/multiseed-coverage-confirmation.json
readonly OUTPUT=${STORAGE}/ContextVLA/artifacts/bcpg-cvpr-followup-${SLURM_JOB_ID}
readonly LOCAL=${PROJECT}/cluster_multiseed_confirmation/cvpr-followup-${SLURM_JOB_ID}

mkdir -p "${OUTPUT}" "${LOCAL}" "${OUTPUT}/.mplconfig"
export PYTHONPATH=${PROJECT}/src:${PROJECT}
export MPLCONFIGDIR=${OUTPUT}/.mplconfig

"${PYTHON}" "${PROJECT}/experiments/backbone_transfer/analysis/analyze_cvpr_followups.py" \
    --report "${SOURCE}" --output-dir "${OUTPUT}" \
    --bootstrap-iterations 10000 --bootstrap-seed 20261118

"${PYTHON}" "${PROJECT}/experiments/backbone_transfer/analysis/render_cvpr_followups.py" \
    --report "${OUTPUT}/cvpr-followup-analysis.json" --output-dir "${OUTPUT}"

sha256sum "${OUTPUT}"/* >"${OUTPUT}/sha256.txt"
cp -a "${OUTPUT}/." "${LOCAL}/"
echo "BCPG_CVPR_FOLLOWUP_OK output=${OUTPUT}"
