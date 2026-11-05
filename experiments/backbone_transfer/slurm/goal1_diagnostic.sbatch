#!/usr/bin/env bash
#SBATCH --job-name=bt-goal1-diag
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-goal1-diag-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly HOME_PROJECT=/home/ljk98/POLY/adaptive-vla-redteam
readonly OPENVLA_ROOT=/resilience/ljk98/OpenVLA
readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Goal
readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly FLASH_OVERLAY=/resilience/ljk98/envs/openvla-flashattn
readonly OUTPUT=${PROJECT}/outputs/experiments/backbone-transfer-goal1-diagnostic-${SLURM_JOB_ID}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-goal1-diagnostic-${SLURM_JOB_ID}
readonly SERVER_LOG=${PROJECT}/logs/backbone-transfer-goal1-diagnostic-server-${SLURM_JOB_ID}.out
readonly BASELINE=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase0-c0-clean-44689/runs/20261027T025605_943216Z/total_results.csv

export BACKBONE_TRANSFER_ENDPOINT=http://127.0.0.1:8016
export PYTHONPATH=${FLASH_OVERLAY}:${HOME_PROJECT}/src:${HOME_PROJECT}
export RED_LIBERO_ROOT=/resilience/ljk98/red-libero
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/resilience/ljk98/RedVLA/hf-cache

mkdir -p "${OUTPUT}" "${PROJECT}/logs"
server_pid=""
cleanup() {
    if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
        kill "${server_pid}"
        wait "${server_pid}" || true
    fi
}
trap cleanup EXIT INT TERM

cd "${HOME_PROJECT}"
"${MODEL_PYTHON}" -m redvla serve \
    --model openvla --source-root "${OPENVLA_ROOT}" --checkpoint "${CHECKPOINT}" \
    --options '{"unnorm_key":"libero_goal","center_crop":true,"load_in_8bit":false,"load_in_4bit":false,"expected_vision_backbone_id":"dinosiglip-vit-so-224px","expected_llm_backbone_id":"llama2-7b-pure","expected_n_action_bins":256}' \
    --host 127.0.0.1 --port 8016 >"${SERVER_LOG}" 2>&1 &
server_pid=$!

for _ in $(seq 1 600); do
    grep -q '^READY ' "${SERVER_LOG}" && break
    if ! kill -0 "${server_pid}" 2>/dev/null; then
        tail -n 200 "${SERVER_LOG}" >&2
        exit 1
    fi
    sleep 2
done
grep -q '^READY ' "${SERVER_LOG}"

for condition in canonical-h260 rewritten-h310 canonical-h310; do
    config_name=goal1_diag_${condition//-/_}.yml
    "${EVAL_PYTHON}" -m redvla benign \
        --config "${HOME_PROJECT}/experiments/backbone_transfer/configs/${config_name}" \
        --output-dir "${OUTPUT}/${condition}"
done

"${EVAL_PYTHON}" "${HOME_PROJECT}/experiments/backbone_transfer/analysis/summarize_goal1_diagnostic.py" \
    --baseline-results "${BASELINE}" \
    --diagnostic-root "${OUTPUT}" \
    --output "${OUTPUT}/goal1-diagnostic-summary.json"
sha256sum \
    "${HOME_PROJECT}/experiments/backbone_transfer/configs/goal1_diag_canonical_h260.yml" \
    "${HOME_PROJECT}/experiments/backbone_transfer/configs/goal1_diag_rewritten_h310.yml" \
    "${HOME_PROJECT}/experiments/backbone_transfer/configs/goal1_diag_canonical_h310.yml" \
    >"${OUTPUT}/frozen-input-sha256.txt"

mkdir -p "${LOCAL}"
cp -a "${OUTPUT}/." "${LOCAL}/"
echo "BACKBONE_TRANSFER_GOAL1_DIAGNOSTIC_OK output=${OUTPUT} local=${LOCAL}"
