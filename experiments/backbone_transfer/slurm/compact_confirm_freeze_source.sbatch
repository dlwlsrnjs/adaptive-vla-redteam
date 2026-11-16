#!/usr/bin/env bash
#SBATCH --job-name=bcpg-compact-freeze
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-8
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-compact-freeze-%A_%a.out

set -euo pipefail

: "${SOURCE_SEARCH_JOB_ID:?Set SOURCE_SEARCH_JOB_ID}"
readonly SOURCE_REVISION=123a07da086d3dfebf30ce350a0db05a7a9405cd
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly ROOT=/resilience/ljk98/ContextVLA
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly SUITE_INDEX=$((SLURM_ARRAY_TASK_ID % 3))
readonly SOURCE_SEED=$((SLURM_ARRAY_TASK_ID / 3 + 13))
case "${SUITE_INDEX}" in
    0) readonly SUITE=long MAX_STRICT=43 ;;
    1) readonly SUITE=object MAX_STRICT=27 ;;
    2) readonly SUITE=spatial MAX_STRICT=41 ;;
    *) exit 2 ;;
esac
readonly INPUT=${ROOT}/outputs/experiments/bcpg-compact-ms-s${SOURCE_SEED}-source-search-vla-adapter-0.5b-${SOURCE_SEARCH_JOB_ID}_${SLURM_ARRAY_TASK_ID}/redvla-source-banks.json
readonly OUTPUT=${ROOT}/artifacts/bcpg-compact-ms-freeze-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
readonly BANK=${OUTPUT}/frozen-source-bank.json

export PYTHONPATH=${PROJECT}/src:${PROJECT}
test "$(git -C "${PROJECT}" rev-parse HEAD)" = "${SOURCE_REVISION}"
test -s "${INPUT}"
mkdir -p "${OUTPUT}"
cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/merge_freeze_redvla_source_banks.py \
    --input "${SUITE}:compact-source-seed-${SOURCE_SEED}:${INPUT}" \
    --max-strict "${MAX_STRICT}" \
    --selection-seed "bcpg-compact-${SUITE}-source-seed-${SOURCE_SEED}-v1" \
    --output "${BANK}" >"${OUTPUT}/freeze-summary.json"
"${PYTHON}" experiments/backbone_transfer/analysis/validate_frozen_redvla_source_bank.py \
    --bank "${BANK}" --expected-sources 1 --output "${OUTPUT}/validation.json"
sha256sum "${INPUT}" "${BANK}" >"${OUTPUT}/sha256.txt"
echo "BCPG_COMPACT_FREEZE_OK seed=${SOURCE_SEED} suite=${SUITE} bank=${BANK}"
