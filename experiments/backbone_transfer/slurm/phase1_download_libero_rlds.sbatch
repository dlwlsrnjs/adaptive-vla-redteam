#!/usr/bin/env bash
#SBATCH --job-name=bt-p1-libero-data
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/artifacts/bt-p1-libero-data-%j.out

set -euo pipefail

readonly PROJECT=/home/ljk98/POLY/adaptive-vla-redteam
readonly PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly DESTINATION=/resilience/ljk98/ContextVLA/data/modified_libero_rlds
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase1-libero-data-${SLURM_JOB_ID}

export HF_HOME=/resilience/ljk98/RedVLA/hf-cache
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "${DESTINATION}" "${LOCAL}"
cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/download_phase1_dataset.py \
    --destination "${DESTINATION}" \
    --output "${LOCAL}/dataset-manifest.json"
echo "BACKBONE_TRANSFER_PHASE1_LIBERO_DATA_OK target=${DESTINATION}"
