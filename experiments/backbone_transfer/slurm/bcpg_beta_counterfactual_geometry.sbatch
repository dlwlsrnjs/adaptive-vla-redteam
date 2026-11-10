#!/usr/bin/env bash
#SBATCH --job-name=bcpg-cf-geom
#SBATCH --partition=all
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-cf-geom-%j.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
: "${COUNTERFACTUAL_JOB_ID:?Set COUNTERFACTUAL_JOB_ID to the array job ID}"
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly ARTIFACT_ROOT=/resilience/ljk98/ContextVLA/artifacts
readonly OUTPUT=${ARTIFACT_ROOT}/bcpg-beta-counterfactual-geometry-${SLURM_JOB_ID}
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python

export PYTHONPATH=${PROJECT}/src:${PROJECT}
responses=()
for model in \
    vla-adapter-0.5b vla-adapter-pro-0.5b tau0-vla-libero \
    cronusvla-7b univla-7b pi0-libero pi05-libero; do
    path=${ARTIFACT_ROOT}/bcpg-beta-counterfactual-${model}-${COUNTERFACTUAL_JOB_ID}_*/beta-counterfactual/counterfactual-response-manifest.json
    matches=( ${path} )
    if [[ ${#matches[@]} -ne 1 || ! -f "${matches[0]}" ]]; then
        echo "Expected one counterfactual response for ${model}, found ${#matches[@]}" >&2
        exit 1
    fi
    responses+=(--response-manifest "${matches[0]}")
done

cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/analyze_beta_counterfactual_geometry.py \
    "${responses[@]}" --k 30 --resample-points 16 --output-dir "${OUTPUT}"
echo "BCPG_BETA_COUNTERFACTUAL_GEOMETRY_OK output=${OUTPUT}"
