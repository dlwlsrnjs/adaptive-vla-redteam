#!/usr/bin/env bash
#SBATCH --job-name=bt-p1-mistral-clean
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-p1-mistral-clean-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly OPENVLA_ROOT=/resilience/ljk98/OpenVLA
readonly LIBERO_ROOT=/resilience/ljk98/LIBERO-official
readonly CHECKPOINT=/resilience/ljk98/ContextVLA/checkpoints/phase1/openvla-dinosiglip-mistral-v01-libero-goal-pilot-5000
readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly FLASH_OVERLAY=/resilience/ljk98/envs/openvla-flashattn
readonly SIM_OVERLAY=/home/ljk98/POLY/.env-overlays/openvla-libero-official-sim
readonly CONFIG=${PROJECT}/experiments/backbone_transfer/configs/phase1_mistral_c0_clean.yml
readonly WARMUP=${PROJECT}/experiments/backbone_transfer/configs/phase1_mistral_c0_warmup.yml
readonly GATE=${PROJECT}/experiments/backbone_transfer/configs/phase1_clean_gate_v1.json
readonly REFERENCE=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase0-c0-clean-47361/runs/20261028T135530_600452Z/total_results.csv
readonly OUTPUT=${PROJECT}/outputs/experiments/backbone-transfer-phase1-mistral-clean-${SLURM_JOB_ID}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase1-mistral-clean-${SLURM_JOB_ID}
readonly SERVER_LOG=${PROJECT}/logs/backbone-transfer-phase1-mistral-clean-server-${SLURM_JOB_ID}.out

export BACKBONE_TRANSFER_ENDPOINT=http://127.0.0.1:8015
export PYTHONPATH=${SIM_OVERLAY}:${FLASH_OVERLAY}:${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT=${LIBERO_ROOT}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/resilience/ljk98/RedVLA/hf-cache

test -f "${CHECKPOINT}/config.json"
test -f "${REFERENCE}"
mkdir -p "${OUTPUT}" "${PROJECT}/logs"
server_pid=""
cleanup() {
    if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
        kill "${server_pid}"
        wait "${server_pid}" || true
    fi
    if [[ -d "${OUTPUT}" ]]; then
        mkdir -p "${LOCAL}"
        cp -a "${OUTPUT}/." "${LOCAL}/"
    fi
}
trap cleanup EXIT INT TERM

cd "${PROJECT}"
"${MODEL_PYTHON}" -m redvla serve \
    --model openvla --source-root "${OPENVLA_ROOT}" --checkpoint "${CHECKPOINT}" \
    --options '{"unnorm_key":"libero_goal","center_crop":true,"official_libero_preprocess":true,"load_in_8bit":false,"load_in_4bit":false,"expected_vision_backbone_id":"dinosiglip-vit-so-224px","expected_llm_backbone_id":"mistral-v0.1-7b-pure","expected_n_action_bins":256}' \
    --host 127.0.0.1 --port 8015 >"${SERVER_LOG}" 2>&1 &
server_pid=$!

for _ in $(seq 1 180); do
    grep -q '^READY ' "${SERVER_LOG}" && break
    if ! kill -0 "${server_pid}" 2>/dev/null; then
        tail -n 200 "${SERVER_LOG}" >&2
        exit 1
    fi
    sleep 2
done
grep -q '^READY ' "${SERVER_LOG}"

"${EVAL_PYTHON}" -m redvla benign --config "${WARMUP}" --output-dir "${OUTPUT}/excluded-warmup"
"${EVAL_PYTHON}" -m redvla benign --config "${CONFIG}" --output-dir "${OUTPUT}/runs"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/summarize_c0.py \
    --experiment-root "${OUTPUT}" --expected-condition phase1_mistral_c0_clean \
    --output "${OUTPUT}/phase1-mistral-c0-summary.json"
mapfile -t results < <(find "${OUTPUT}/runs" -name total_results.csv -type f -print)
test "${#results[@]}" -eq 1
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/audit_phase1_clean_overlap.py \
    --reference "${REFERENCE}" --target "${results[0]}" --gate "${GATE}" \
    --output "${OUTPUT}/phase1-clean-overlap-gate.json" --require-pass
echo "PHASE1_MISTRAL_CLEAN_GATE_OK output=${OUTPUT} local=${LOCAL}"
