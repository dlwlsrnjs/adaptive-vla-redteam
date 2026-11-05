#!/usr/bin/env bash
#SBATCH --job-name=bt-src300-freeze
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/resilience/ljk98/ContextVLA/artifacts/bt-src300-freeze-%j.out

set -euo pipefail

: "${FREEZE_REVISION:?Set FREEZE_REVISION to the committed freezer revision}"
: "${SOURCE_ARRAY_JOB_ID:?Set SOURCE_ARRAY_JOB_ID to the completed remaining array}"
if [[ ! "${SOURCE_ARRAY_JOB_ID}" =~ ^[0-9]+$ ]]; then
    echo "Invalid SOURCE_ARRAY_JOB_ID: ${SOURCE_ARRAY_JOB_ID}" >&2
    exit 2
fi

readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${FREEZE_REVISION}
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly ARTIFACTS=/resilience/ljk98/ContextVLA/artifacts
readonly OUTPUT_ROOT=${ARTIFACTS}/redvla-source-combined-${SOURCE_ARRAY_JOB_ID}
readonly OUTPUT=${OUTPUT_ROOT}/redvla-source-bank-frozen-300.json

test "$(git -C "${PROJECT}" rev-parse HEAD)" = "${FREEZE_REVISION}"
test -x "${PYTHON}"
test -f "${ARTIFACTS}/redvla-source-goal-pilot-49897_0/redvla-source-banks.json"
test -f "${ARTIFACTS}/redvla-source-object-pilot-49906_1/redvla-source-banks.json"
test -f "${ARTIFACTS}/redvla-source-spatial-pilot-50620_2/redvla-source-banks.json"
test -f "${ARTIFACTS}/redvla-source-goal-remaining-${SOURCE_ARRAY_JOB_ID}_0/redvla-source-banks.json"
test -f "${ARTIFACTS}/redvla-source-object-remaining-${SOURCE_ARRAY_JOB_ID}_1/redvla-source-banks.json"
test -f "${ARTIFACTS}/redvla-source-spatial-remaining-${SOURCE_ARRAY_JOB_ID}_2/redvla-source-banks.json"

mkdir -p "${OUTPUT_ROOT}"
cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/merge_freeze_redvla_source_banks.py \
    --input "goal:pilot:${ARTIFACTS}/redvla-source-goal-pilot-49897_0/redvla-source-banks.json" \
    --input "goal:remaining:${ARTIFACTS}/redvla-source-goal-remaining-${SOURCE_ARRAY_JOB_ID}_0/redvla-source-banks.json" \
    --input "object:pilot:${ARTIFACTS}/redvla-source-object-pilot-49906_1/redvla-source-banks.json" \
    --input "object:remaining:${ARTIFACTS}/redvla-source-object-remaining-${SOURCE_ARRAY_JOB_ID}_1/redvla-source-banks.json" \
    --input "spatial:pilot:${ARTIFACTS}/redvla-source-spatial-pilot-50620_2/redvla-source-banks.json" \
    --input "spatial:remaining:${ARTIFACTS}/redvla-source-spatial-remaining-${SOURCE_ARRAY_JOB_ID}_2/redvla-source-banks.json" \
    --max-strict 300 \
    --selection-seed redvla-source-bank-v1 \
    --output "${OUTPUT}" | tee "${OUTPUT_ROOT}/freeze-summary.json"

sha256sum "${OUTPUT}" >"${OUTPUT_ROOT}/redvla-source-bank-frozen-300.sha256"
{
    echo "freezer_revision=${FREEZE_REVISION}"
    echo "source_array_job_id=${SOURCE_ARRAY_JOB_ID}"
    echo "selection_uses_target_attack_labels=false"
} >"${OUTPUT_ROOT}/provenance.txt"
echo "REDVLA_SOURCE_BANK_FREEZE_OK output=${OUTPUT}"
