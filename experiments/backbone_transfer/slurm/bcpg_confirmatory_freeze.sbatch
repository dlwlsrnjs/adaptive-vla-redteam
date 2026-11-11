#!/usr/bin/env bash
#SBATCH --job-name=bcpg-confirm-freeze
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0-6
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-confirm-freeze-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the experiment revision}"
: "${LIGHT_SOURCE_SEARCH_JOB_ID:?Set LIGHT_SOURCE_SEARCH_JOB_ID}"
: "${HEAVY_SOURCE_SEARCH_JOB_ID:?Set HEAVY_SOURCE_SEARCH_JOB_ID}"
readonly TAU0_SOURCE_SEARCH_JOB_ID=${TAU0_SOURCE_SEARCH_JOB_ID:-${LIGHT_SOURCE_SEARCH_JOB_ID}}
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly ROOT=/resilience/ljk98/ContextVLA
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
models=(
    vla-adapter-0.5b vla-adapter-pro-0.5b tau0-vla-libero
    cronusvla-7b univla-7b pi0-libero pi05-libero
)
readonly MODEL_ID=${models[SLURM_ARRAY_TASK_ID]}
if [[ ${SLURM_ARRAY_TASK_ID} -eq 2 ]]; then
    readonly SEARCH_JOB_ID=${TAU0_SOURCE_SEARCH_JOB_ID}
elif [[ ${SLURM_ARRAY_TASK_ID} -eq 3 ]]; then
    readonly SEARCH_JOB_ID=${HEAVY_SOURCE_SEARCH_JOB_ID}
else
    readonly SEARCH_JOB_ID=${LIGHT_SOURCE_SEARCH_JOB_ID}
fi
readonly SEARCH_TAG=bcpg-confirmatory-source-search-${MODEL_ID}-${SEARCH_JOB_ID}_${SLURM_ARRAY_TASK_ID}
readonly INPUT=${ROOT}/outputs/experiments/${SEARCH_TAG}/redvla-source-banks.json
readonly TAG=bcpg-confirmatory-freeze-${MODEL_ID}-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
readonly OUTPUT=${ROOT}/artifacts/${TAG}
readonly BANK=${OUTPUT}/frozen-source-bank.json

export PYTHONPATH=${PROJECT}/src:${PROJECT}
test "$(git -C "${PROJECT}" rev-parse HEAD)" = "${SOURCE_REVISION}"
test -f "${INPUT}"
mkdir -p "${OUTPUT}"
cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/merge_freeze_redvla_source_banks.py \
    --input "goal:confirmatory-${MODEL_ID}:${INPUT}" --max-strict 15 \
    --selection-seed "bcpg-confirmatory-${MODEL_ID}-v1" \
    --output "${BANK}" >"${OUTPUT}/freeze-summary.json"
"${PYTHON}" experiments/backbone_transfer/analysis/validate_frozen_redvla_source_bank.py \
    --bank "${BANK}" --expected-sources 1 --output "${OUTPUT}/validation.json"
sha256sum "${INPUT}" "${BANK}" >"${OUTPUT}/sha256.txt"
echo "BCPG_CONFIRMATORY_FREEZE_OK model_id=${MODEL_ID} bank=${BANK}"
