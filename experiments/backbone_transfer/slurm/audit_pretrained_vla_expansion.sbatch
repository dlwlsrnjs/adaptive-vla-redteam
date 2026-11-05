#!/usr/bin/env bash
#SBATCH --job-name=bt-audit-expand
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-audit-expand-%j.out

set -euo pipefail

readonly PROJECT=/home/ljk98/POLY/adaptive-vla-redteam
readonly MANIFEST=${PROJECT}/experiments/backbone_transfer/configs/pretrained_vla_expansion_v1.json
readonly AUDITOR=${PROJECT}/experiments/backbone_transfer/analysis/audit_pretrained_vla_expansion.py
readonly OUTPUT_ROOT=/resilience/ljk98/ContextVLA/artifacts/pretrained-vla-expansion-audit-${SLURM_JOB_ID}

mkdir -p "${OUTPUT_ROOT}"
python3 "${AUDITOR}" --manifest "${MANIFEST}" --output "${OUTPUT_ROOT}/audit.json"
df -h /resilience/ljk98 >"${OUTPUT_ROOT}/capacity.txt"
echo "PRETRAINED_EXPANSION_AUDIT_OK output=${OUTPUT_ROOT}/audit.json"
