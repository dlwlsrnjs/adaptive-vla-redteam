#!/usr/bin/env bash
#SBATCH --job-name=bcpg-chunk-geom
#SBATCH --partition=all
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-chunk-geom-%j.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
: "${MERGE_JOB_ID:?Set MERGE_JOB_ID to the BETA union merge job ID}"
: "${STATIC_JOB_ID:?Set STATIC_JOB_ID to the BETA static array ID}"
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly ARTIFACT_ROOT=/resilience/ljk98/ContextVLA/artifacts
readonly BETA_MANIFEST=${ARTIFACT_ROOT}/betg-beta-goal-union-${MERGE_JOB_ID}/beta-s-union-manifest.json
readonly OUTPUT=${ARTIFACT_ROOT}/bcpg-beta-chunk-geometry-${SLURM_JOB_ID}
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python

export PYTHONPATH=${PROJECT}/src:${PROJECT}
responses=()
for model in \
    vla-adapter-0.5b vla-adapter-pro-0.5b tau0-vla-libero \
    cronusvla-7b univla-7b pi0-libero pi05-libero; do
    pattern=${ARTIFACT_ROOT}/betg-beta-goal-static-${model}-${STATIC_JOB_ID}_*/beta-static/model-response-manifest.json
    matches=( ${pattern} )
    if [[ ${#matches[@]} -ne 1 || ! -f "${matches[0]}" ]]; then
        echo "Expected one static response for ${model}, found ${#matches[@]}" >&2
        exit 1
    fi
    responses+=(--response-manifest "${matches[0]}")
done

cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/analyze_beta_chunk_geometry.py \
    --beta-manifest "${BETA_MANIFEST}" "${responses[@]}" \
    --k 100 --resample-points 16 --output-dir "${OUTPUT}"
echo "BCPG_BETA_CHUNK_GEOMETRY_OK output=${OUTPUT}"
