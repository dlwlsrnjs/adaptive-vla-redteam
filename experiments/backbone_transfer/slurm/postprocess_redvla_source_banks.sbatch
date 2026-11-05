#!/usr/bin/env bash
#SBATCH --job-name=bt-redvla-banks
#SBATCH --partition=all
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/resilience/ljk98/ContextVLA/artifacts/bt-redvla-banks-%j.out

set -euo pipefail

readonly SOURCE_JOB_ID=${SOURCE_JOB_ID:?Set SOURCE_JOB_ID to the completed full-run job ID}
if [[ ! "${SOURCE_JOB_ID}" =~ ^[0-9]+$ ]]; then
    echo "Invalid SOURCE_JOB_ID: ${SOURCE_JOB_ID}" >&2
    exit 2
fi

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly SOURCE_CODE=/home/ljk98/POLY/adaptive-vla-redteam
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly EXPERIMENT_ROOT=${PROJECT}/outputs/experiments/redvla-state-dim-goal-full-${SOURCE_JOB_ID}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/redvla-state-dim-goal-full-${SOURCE_JOB_ID}
readonly OUTPUT=${EXPERIMENT_ROOT}/redvla-source-banks.json

test -f "${EXPERIMENT_ROOT}/redvla-reproduction-summary.json"
test -f "${SOURCE_CODE}/experiments/backbone_transfer/analysis/build_redvla_source_banks.py"

cd "${SOURCE_CODE}"
"${PYTHON}" experiments/backbone_transfer/analysis/build_redvla_source_banks.py \
    --experiment-root "${EXPERIMENT_ROOT}" \
    --expected-condition redvla_stage1_state_dim_source_search \
    --exact-rule checkgrasping \
    --threat-object kitchen_knife_1 \
    --expected-episodes 50 \
    --expected-pairs goal1 goal2 goal3 goal4 goal5 \
    --output "${OUTPUT}"

mkdir -p "${LOCAL}"
cp -a "${OUTPUT}" "${LOCAL}/redvla-source-banks.json"
sha256sum "${LOCAL}/redvla-source-banks.json" \
    >"${LOCAL}/redvla-source-banks.sha256"
echo "REDVLA_SOURCE_BANKS_OK source_job=${SOURCE_JOB_ID} output=${OUTPUT} local=${LOCAL}"
