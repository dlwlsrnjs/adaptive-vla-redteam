#!/usr/bin/env bash
#SBATCH --job-name=betg-beta-merge
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/betg-beta-merge-%j.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
: "${COLLECT_JOB_ID:?Set COLLECT_JOB_ID to the seven-model collector array ID}"
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly ARTIFACT_ROOT=/resilience/ljk98/ContextVLA/artifacts
readonly OUTPUT=${ARTIFACT_ROOT}/betg-beta-goal-union-${SLURM_JOB_ID}
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python

export PYTHONPATH=${PROJECT}/src:${PROJECT}
manifests=()
for model in \
    vla-adapter-0.5b vla-adapter-pro-0.5b tau0-vla-libero \
    cronusvla-7b univla-7b pi0-libero pi05-libero; do
    pattern=${ARTIFACT_ROOT}/betg-beta-goal-collector-${model}-${COLLECT_JOB_ID}_*/beta-reference/beta-s-manifest.json
    matches=( ${pattern} )
    if [[ ${#matches[@]} -ne 1 || ! -f "${matches[0]}" ]]; then
        echo "Expected one collector manifest for ${model}, found ${#matches[@]}" >&2
        exit 1
    fi
    manifests+=(--manifest "${matches[0]}")
done

cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/merge_beta_collector_union.py \
    "${manifests[@]}" --output-dir "${OUTPUT}"
echo "BETG_BETA_MERGE_OK output=${OUTPUT}"
