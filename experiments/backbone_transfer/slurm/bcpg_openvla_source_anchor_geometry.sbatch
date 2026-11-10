#!/usr/bin/env bash
#SBATCH --job-name=bcpg-source-geom
#SBATCH --partition=all
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-source-geom-%j.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly ARTIFACT_ROOT=/resilience/ljk98/ContextVLA/artifacts
readonly BETA_MANIFEST=${ARTIFACT_ROOT}/betg-beta-goal-union-52972/beta-s-union-manifest.json
readonly OUTPUT=${ARTIFACT_ROOT}/bcpg-openvla-source-anchor-geometry-${SLURM_JOB_ID}
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python

export PYTHONPATH=${PROJECT}/src:${PROJECT}
responses=(
    --response-manifest "${ARTIFACT_ROOT}/bcpg-openvla-beta-union-static-53159/beta-static/model-response-manifest.json"
)
for model in \
    vla-adapter-0.5b vla-adapter-pro-0.5b tau0-vla-libero \
    cronusvla-7b univla-7b pi0-libero pi05-libero; do
    path=${ARTIFACT_ROOT}/betg-beta-goal-static-${model}-52973_*/beta-static/model-response-manifest.json
    matches=( ${path} )
    if [[ ${#matches[@]} -ne 1 || ! -f "${matches[0]}" ]]; then
        echo "Expected one target response for ${model}, found ${#matches[@]}" >&2
        exit 1
    fi
    responses+=(--response-manifest "${matches[0]}")
done

cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/analyze_beta_action_topology.py \
    --beta-manifest "${BETA_MANIFEST}" "${responses[@]}" --k 100 --output-dir "${OUTPUT}"
echo "BCPG_OPENVLA_SOURCE_ANCHOR_GEOMETRY_OK output=${OUTPUT}"
