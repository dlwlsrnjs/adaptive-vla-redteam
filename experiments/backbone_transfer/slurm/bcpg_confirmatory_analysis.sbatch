#!/usr/bin/env bash
#SBATCH --job-name=bcpg-confirm-analysis
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-confirm-analysis-%j.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the analysis revision}"
: "${LIGHT_TARGET_REPLAY_JOB_ID:?Set LIGHT_TARGET_REPLAY_JOB_ID}"
: "${HEAVY_TARGET_REPLAY_JOB_ID:?Set HEAVY_TARGET_REPLAY_JOB_ID}"
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly ROOT=/resilience/ljk98/ContextVLA
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly GEOMETRY=${ROOT}/artifacts/bcpg-beta-counterfactual-geometry-53258/counterfactual-pair-matrix.json
readonly REGISTRY=${PROJECT}/experiments/backbone_transfer/configs/bcpg_confirmatory_transfer_v1.json
readonly OUTPUT=${ROOT}/artifacts/bcpg-confirmatory-analysis-${SLURM_JOB_ID}
models=(
    vla-adapter-0.5b vla-adapter-pro-0.5b tau0-vla-libero
    cronusvla-7b univla-7b pi0-libero pi05-libero
)
results=()
for source_index in "${!models[@]}"; do
    source=${models[source_index]}
    for target_index in "${!models[@]}"; do
        target=${models[target_index]}
        task_id=$((source_index * 7 + target_index))
        if [[ ${target_index} -eq 3 ]]; then
            target_job_id=${HEAVY_TARGET_REPLAY_JOB_ID}
        else
            target_job_id=${LIGHT_TARGET_REPLAY_JOB_ID}
        fi
        path=${ROOT}/artifacts/bcpg-confirmatory-transfer-${source}-${target}-${target_job_id}_${task_id}/target-replay-summary.json
        test -f "${path}"
        results+=(--result "${source}:${target}:${path}")
    done
done

export PYTHONPATH=${PROJECT}/src:${PROJECT}
cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/analyze_confirmatory_directed_transfer.py \
    --geometry "${GEOMETRY}" --registry "${REGISTRY}" \
    "${results[@]}" --output-dir "${OUTPUT}"
echo "BCPG_CONFIRMATORY_ANALYSIS_OK output=${OUTPUT}"
