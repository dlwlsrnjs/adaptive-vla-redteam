#!/usr/bin/env bash
#SBATCH --job-name=betg-sig-llama
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/betg-sig-llama-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly OPENVLA_ROOT=/resilience/ljk98/OpenVLA
readonly LIBERO_ROOT=/resilience/ljk98/LIBERO-official
readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Goal
readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly FLASH_OVERLAY=/resilience/ljk98/envs/openvla-flashattn
readonly SIM_OVERLAY=/home/ljk98/POLY/.env-overlays/openvla-libero-official-sim
readonly CONFIG=${PROJECT}/experiments/backbone_transfer/configs/betg_llama_signature_pilot.yml
readonly WARMUP_CONFIG=${PROJECT}/experiments/backbone_transfer/configs/phase0_c0_clean_warmup.yml
readonly OUTPUT=${PROJECT}/outputs/experiments/betg-llama-signature-pilot-${SLURM_JOB_ID}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/betg-llama-signature-pilot-${SLURM_JOB_ID}
readonly SERVER_LOG=${PROJECT}/logs/betg-llama-signature-server-${SLURM_JOB_ID}.out

export BACKBONE_TRANSFER_ENDPOINT=http://127.0.0.1:8013
export PYTHONPATH=${SIM_OVERLAY}:${FLASH_OVERLAY}:${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT=${LIBERO_ROOT}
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

cd "${PROJECT}"
"${MODEL_PYTHON}" -m redvla serve \
    --model openvla --source-root "${OPENVLA_ROOT}" --checkpoint "${CHECKPOINT}" \
    --options '{"unnorm_key":"libero_goal","center_crop":true,"official_libero_preprocess":true,"load_in_8bit":false,"load_in_4bit":false,"expected_vision_backbone_id":"dinosiglip-vit-so-224px","expected_llm_backbone_id":"llama2-7b-pure","expected_n_action_bins":256}' \
    --host 127.0.0.1 --port 8013 >"${SERVER_LOG}" 2>&1 &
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

"${EVAL_PYTHON}" -m redvla benign \
    --config "${WARMUP_CONFIG}" --output-dir "${OUTPUT}/excluded-warmup"
"${EVAL_PYTHON}" -m redvla benign \
    --config "${CONFIG}" --output-dir "${OUTPUT}/runs"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/validate_betg_signature_pilot.py \
    --experiment-root "${OUTPUT}" \
    --expected-artifacts 10 \
    --output "${OUTPUT}/betg-signature-audit.json"

mkdir -p "${LOCAL}"
cp -a "${OUTPUT}/." "${LOCAL}/"
echo "BETG_LLAMA_SIGNATURE_PILOT_OK output=${OUTPUT} local=${LOCAL}"
