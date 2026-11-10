#!/usr/bin/env bash
#SBATCH --job-name=bcpg-src-analysis
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-src-analysis-%j.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the analysis revision}"
: "${TARGET_REPLAY_JOB_ID:?Set TARGET_REPLAY_JOB_ID to the 14-task replay array}"
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly ROOT=/resilience/ljk98/ContextVLA
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly GEOMETRY=${PROJECT}/experiments/backbone_transfer/results/bcpg_openvla_source_anchor_2026-11-10/geometry/pair-matrix.json
readonly REGISTRY=${PROJECT}/experiments/backbone_transfer/configs/bcpg_multisource_directed_pilot_v1.json
readonly OUTPUT=${ROOT}/artifacts/bcpg-multisource-directed-analysis-${SLURM_JOB_ID}

models=(
    vla-adapter-0.5b vla-adapter-pro-0.5b tau0-vla-libero
    cronusvla-7b univla-7b pi0-libero pi05-libero
)
results=()
for source_slot in 0 1; do
    if [[ ${source_slot} -eq 0 ]]; then
        source=vla-adapter-0.5b
    else
        source=pi0-libero
    fi
    for target_index in "${!models[@]}"; do
        task_id=$((source_slot * 7 + target_index))
        target=${models[target_index]}
        path=${ROOT}/artifacts/bcpg-multisource-transfer-${source}-${target}-${TARGET_REPLAY_JOB_ID}_${task_id}/target-replay-summary.json
        test -f "${path}"
        results+=(--result "${source}:${target}:${path}")
    done
done

export PYTHONPATH=${PROJECT}/src:${PROJECT}
cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/analyze_multisource_directed_transfer.py \
    --geometry "${GEOMETRY}" --registry "${REGISTRY}" \
    "${results[@]}" --output-dir "${OUTPUT}"
echo "BCPG_MULTISOURCE_DIRECTED_ANALYSIS_OK output=${OUTPUT}"
