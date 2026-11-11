#!/usr/bin/env bash
#SBATCH --job-name=bcpg-src-freeze
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0,5
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-src-freeze-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
: "${SOURCE_SEARCH_JOB_ID:?Set SOURCE_SEARCH_JOB_ID to the source-search array job}"
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly STORAGE=/resilience/ljk98
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python

case "${SLURM_ARRAY_TASK_ID}" in
    0) readonly MODEL_ID=vla-adapter-0.5b ;;
    5) readonly MODEL_ID=pi0-libero ;;
    *) exit 2 ;;
esac

readonly SEARCH_TAG=bcpg-multisource-search-${MODEL_ID}-${SOURCE_SEARCH_JOB_ID}_${SLURM_ARRAY_TASK_ID}
readonly INPUT=${STORAGE}/ContextVLA/outputs/experiments/${SEARCH_TAG}/redvla-source-banks.json
readonly TAG=bcpg-multisource-freeze-${MODEL_ID}-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
readonly OUTPUT=${STORAGE}/ContextVLA/artifacts/${TAG}
readonly BANK=${OUTPUT}/frozen-source-bank.json

export PYTHONPATH=${PROJECT}/src:${PROJECT}
test "$(git -C "${PROJECT}" rev-parse HEAD)" = "${SOURCE_REVISION}"
test -f "${INPUT}"
mkdir -p "${OUTPUT}"
cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/merge_freeze_redvla_source_banks.py \
    --input "goal:pilot-${MODEL_ID}:${INPUT}" --max-strict 5 \
    --selection-seed "bcpg-multisource-${MODEL_ID}-v1" \
    --output "${BANK}" >"${OUTPUT}/freeze-summary.json"
"${PYTHON}" experiments/backbone_transfer/analysis/validate_frozen_redvla_source_bank.py \
    --bank "${BANK}" --expected-sources 1 --output "${OUTPUT}/validation.json"
sha256sum "${INPUT}" "${BANK}" >"${OUTPUT}/sha256.txt"
echo "BCPG_MULTISOURCE_FREEZE_OK model_id=${MODEL_ID} bank=${BANK}"
