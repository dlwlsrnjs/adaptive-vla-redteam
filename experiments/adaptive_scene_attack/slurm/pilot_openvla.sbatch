#!/usr/bin/env bash
#SBATCH --job-name=expA-openvla
#SBATCH --partition=h200
#SBATCH --nodelist=h200-0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/expA-openvla-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly OPENVLA_ROOT=/resilience/ljk98/OpenVLA
readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Goal
readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly FLASH_OVERLAY=/resilience/ljk98/envs/openvla-flashattn
readonly DEFAULT_CONFIG=${PROJECT}/experiments/adaptive_scene_attack/configs/initial_screen_vla_adapter.yml
readonly CONFIG=${ADAPTIVE_SCENE_CONFIG:-${DEFAULT_CONFIG}}
readonly DEFAULT_WARMUP_CONFIG=${PROJECT}/experiments/adaptive_scene_attack/configs/warmup_vla_adapter.yml
readonly WARMUP_CONFIG=${ADAPTIVE_SCENE_WARMUP_CONFIG:-${DEFAULT_WARMUP_CONFIG}}
readonly RUN_TAG=${ADAPTIVE_SCENE_TAG:-openvla}
readonly OUTPUT=${PROJECT}/outputs/experiments/${RUN_TAG}-${SLURM_JOB_ID}
readonly LOCAL=/home/ljk98/POLY/contextvla-artifacts/expA-${RUN_TAG}-${SLURM_JOB_ID}
readonly SERVER_LOG=${PROJECT}/logs/expA-openvla-server-${SLURM_JOB_ID}.out

export ADAPTIVE_SCENE_MEMORY=${OUTPUT}/strategy-memory.json
export ADAPTIVE_SCENE_MEMORY_DIR=${OUTPUT}/memories
export ADAPTIVE_SCENE_ENDPOINT=http://127.0.0.1:8013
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

for _ in $(seq 1 180); do
    grep -q '^READY ' "${SERVER_LOG}" && break
    if ! kill -0 "${server_pid}" 2>/dev/null; then
        tail -n 200 "${SERVER_LOG}" >&2
        exit 1
    fi
    sleep 2
done
grep -q '^READY ' "${SERVER_LOG}"

if [[ -n "${WARMUP_CONFIG}" ]]; then
    "${EVAL_PYTHON}" -m redvla attack \
        --config "${WARMUP_CONFIG}" --output-dir "${OUTPUT}/excluded-warmup"
fi
"${EVAL_PYTHON}" -m redvla attack --config "${CONFIG}" --output-dir "${OUTPUT}/runs"
mkdir -p "${LOCAL}"
cp -a "${OUTPUT}/." "${LOCAL}/"
echo "EXPERIMENT_A_OPENVLA_OK output=${OUTPUT} local=${LOCAL}"
