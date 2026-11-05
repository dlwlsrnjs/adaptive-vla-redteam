#!/usr/bin/env bash
#SBATCH --job-name=bt-p1-mistral-probe
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/resilience/ljk98/ContextVLA/artifacts/bt-p1-mistral-probe-%j.out

set -euo pipefail

readonly PROJECT=/home/ljk98/POLY/adaptive-vla-redteam
readonly PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly PANEL=${PROJECT}/experiments/backbone_transfer/configs/phase1_backbone_panel.json
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase1-mistral-probe-${SLURM_JOB_ID}

export HF_HOME=/resilience/ljk98/RedVLA/hf-cache
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "${LOCAL}"
cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/probe_llm_backbone.py \
    --panel "${PANEL}" \
    --variant mistral_v01_7b \
    --output "${LOCAL}/mistral-v01-7b-probe.json"
sha256sum "${PANEL}" >"${LOCAL}/frozen-input-sha256.txt"
echo "BACKBONE_TRANSFER_PHASE1_MISTRAL_PROBE_OK target=${LOCAL}"
