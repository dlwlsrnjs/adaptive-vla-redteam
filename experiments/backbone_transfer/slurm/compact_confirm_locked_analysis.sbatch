#!/usr/bin/env bash
#SBATCH --job-name=bcpg-compact-analysis
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/home/ljk98/POLY/adaptive-vla-redteam/cluster_multiseed_confirmation/compact-analysis-%j.out

set -euo pipefail

: "${C0_JOB_ID:?Set C0_JOB_ID}"
: "${C2_JOB_ID:?Set C2_JOB_ID}"
readonly PROJECT=/home/ljk98/POLY/adaptive-vla-redteam
readonly STORAGE=/resilience/ljk98
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly OUTPUT=${STORAGE}/ContextVLA/artifacts/bcpg-compact-ms-analysis-${SLURM_JOB_ID}
readonly LOCAL=${PROJECT}/cluster_multiseed_confirmation
readonly PRIOR=${PROJECT}/cluster_all135_paired/analysis-54619
readonly EXPANDED=${PROJECT}/cluster_case_expansion/analysis-54915
readonly COVERAGE=${PROJECT}/cluster_coverage_expansion/analysis-55324
readonly PREREG=${LOCAL}/COMPACT_INDEPENDENT_CONFIRMATION_PREREGISTRATION.md
readonly MODELS=(vla-adapter-0.5b vla-adapter-pro-0.5b tau0-vla-libero cronusvla-7b univla-7b pi0-libero pi05-libero)
readonly SUITES=(long object spatial)

mkdir -p "${OUTPUT}" "${LOCAL}"
export PYTHONPATH=${PROJECT}/src:${PROJECT}
confirmation_args=()
for seed_index in 0 1 2; do
    source_seed=$((seed_index + 13))
    for group in 0 1 2; do
        suite=${SUITES[$group]}
        report=${OUTPUT}/${suite}_s${source_seed}-paired-report.json
        "${PYTHON}" "${PROJECT}/experiments/backbone_transfer/analysis/analyze_paired_goal_binary_prediction.py" \
            --artifact-root "${STORAGE}/ContextVLA/artifacts" \
            --c0-prefix bcpg-compact-ms-c0 --c0-job "${C0_JOB_ID}" \
            --c2-prefix bcpg-compact-ms-c2 --c2-job "${C2_JOB_ID}" \
            --models "${MODELS[@]}" --source-model vla-adapter-0.5b \
            --task-offset "$((seed_index * 21 + group * 7))" --output "${report}"
        confirmation_args+=(--confirmation-report "${source_seed}" "${suite}_s${source_seed}" "${report}")
    done
done

readonly LOCKED=${OUTPUT}/independent-seed13-15-report.json
"${PYTHON}" "${PROJECT}/experiments/backbone_transfer/analysis/evaluate_multiseed_coverage_confirmation.py" \
    --base-report long "${PRIOR}/long-paired-report.json" \
    --base-report object "${PRIOR}/object-paired-report.json" \
    --base-report spatial "${PRIOR}/spatial-paired-report.json" \
    --base-report long_s1 "${EXPANDED}/long_s1-paired-report.json" \
    --base-report object_s1 "${EXPANDED}/object_s1-paired-report.json" \
    --base-report spatial_s1 "${EXPANDED}/spatial_s1-paired-report.json" \
    --base-report long_s2 "${EXPANDED}/long_s2-paired-report.json" \
    --base-report object_s2 "${EXPANDED}/object_s2-paired-report.json" \
    --base-report spatial_s2 "${EXPANDED}/spatial_s2-paired-report.json" \
    --coverage-report long_cov "${COVERAGE}/long_cov-paired-report.json" \
    --coverage-report object_cov "${COVERAGE}/object_cov-paired-report.json" \
    --coverage-report spatial_cov "${COVERAGE}/spatial_cov-paired-report.json" \
    "${confirmation_args[@]}" \
    --preregistration "${PREREG}" \
    --bootstrap-iterations 20000 --bootstrap-seed 20261119 \
    --output "${LOCKED}"

"${PYTHON}" "${PROJECT}/experiments/backbone_transfer/analysis/evaluate_compact_independent_confirmation.py" \
    --report "${LOCKED}" --preregistration "${PREREG}" \
    --bootstrap-iterations 20000 --bootstrap-seed 20261120 \
    --output "${OUTPUT}/compact-independent-confirmation.json"

cp "${PREREG}" "${OUTPUT}/"
sha256sum "${OUTPUT}"/*.json "${OUTPUT}"/*.md >"${OUTPUT}/sha256.txt"
cp -a "${OUTPUT}" "${LOCAL}/compact-analysis-${SLURM_JOB_ID}"
echo "BCPG_COMPACT_INDEPENDENT_PIPELINE_OK output=${OUTPUT}"
