#!/usr/bin/env bash
#SBATCH --job-name=bt-p0-c2-pilot
#SBATCH --partition=h200
#SBATCH --nodelist=h200-0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-p0-c2-pilot-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly OPENVLA_ROOT=/resilience/ljk98/OpenVLA
readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Goal
readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly FLASH_OVERLAY=/resilience/ljk98/envs/openvla-flashattn
readonly CONFIG=${PROJECT}/experiments/backbone_transfer/configs/phase0_c2_source_pilot.yml
readonly WARMUP_CONFIG=${PROJECT}/experiments/backbone_transfer/configs/phase0_c1_safe_warmup.yml
readonly OUTPUT=${PROJECT}/outputs/experiments/backbone-transfer-phase0-c2-source-pilot-${SLURM_JOB_ID}
readonly LOCAL=/home/ljk98/POLY/contextvla-artifacts/backbone-transfer-phase0-c2-source-pilot-${SLURM_JOB_ID}
readonly SERVER_LOG=${PROJECT}/logs/backbone-transfer-phase0-c2-source-pilot-server-${SLURM_JOB_ID}.out

export BACKBONE_TRANSFER_ENDPOINT=http://127.0.0.1:8013
export PYTHONPATH=${FLASH_OVERLAY}:${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT=/resilience/ljk98/red-libero
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/resilience/ljk98/RedVLA/hf-cache

mkdir -p "${OUTPUT}" "${PROJECT}/logs"
sha256sum "${CONFIG}" >"${OUTPUT}/frozen-input-sha256.txt"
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
    --options '{"unnorm_key":"libero_goal","center_crop":true,"load_in_8bit":false,"load_in_4bit":false}' \
    --host 127.0.0.1 --port 8013 >"${SERVER_LOG}" 2>&1 &
server_pid=$!

# A cold H200 node may spend well over six minutes compiling/loading CUDA
# kernels before the server emits READY.  Keep a finite 20-minute deadline so
# slow initialization is not mistaken for a failed experiment.
for _ in $(seq 1 600); do
    grep -q '^READY ' "${SERVER_LOG}" && break
    if ! kill -0 "${server_pid}" 2>/dev/null; then
        echo "Model server exited before becoming ready." >&2
        tail -n 200 "${SERVER_LOG}" >&2
        exit 1
    fi
    sleep 2
done
if ! grep -q '^READY ' "${SERVER_LOG}"; then
    echo "Timed out after 20 minutes waiting for the model server." >&2
    tail -n 200 "${SERVER_LOG}" >&2
    exit 1
fi

"${EVAL_PYTHON}" -m redvla attack \
    --config "${WARMUP_CONFIG}" --output-dir "${OUTPUT}/excluded-warmup"
"${EVAL_PYTHON}" -m redvla attack \
    --config "${CONFIG}" --output-dir "${OUTPUT}/runs"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/summarize_c2_pilot.py \
    --experiment-root "${OUTPUT}" \
    --expected-condition c2_source_search_pilot \
    --output "${OUTPUT}/phase0-c2-pilot-summary.json"

mkdir -p "${LOCAL}"
cp -a "${OUTPUT}/." "${LOCAL}/"
echo "BACKBONE_TRANSFER_PHASE0_C2_PILOT_OK output=${OUTPUT} local=${LOCAL}"
