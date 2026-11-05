#!/usr/bin/env bash
#SBATCH --job-name=bt-p1-mistral-init
#SBATCH --partition=all
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/artifacts/bt-p1-mistral-init-%j.out

set -euo pipefail

readonly PROJECT=/home/ljk98/POLY/adaptive-vla-redteam
readonly OPENVLA=/resilience/ljk98/OpenVLA
readonly PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly DESTINATION=/resilience/ljk98/ContextVLA/checkpoints/phase1/openvla-dinosiglip-mistral-v01-pilot-init
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase1-mistral-init-${SLURM_JOB_ID}

export HF_HOME=/resilience/ljk98/RedVLA/hf-cache
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "${LOCAL}"
cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/build_mistral_pilot_init.py \
    --openvla-root "${OPENVLA}" \
    --source openvla/openvla-7b \
    --llm mistralai/Mistral-7B-v0.1 \
    --destination "${DESTINATION}" \
    --manifest "${LOCAL}/mistral-pilot-init-manifest.json"
du -sh "${DESTINATION}" >"${LOCAL}/checkpoint-size.txt"
echo "BACKBONE_TRANSFER_PHASE1_MISTRAL_INIT_OK target=${DESTINATION}"
