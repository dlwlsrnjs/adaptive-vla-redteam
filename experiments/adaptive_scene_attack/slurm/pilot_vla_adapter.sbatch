#!/usr/bin/env bash
#SBATCH --job-name=expA-adaptive-scene
#SBATCH --partition=rtx6000
#SBATCH --nodelist=rtx6000-0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/expA-adaptive-scene-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly BASELINE=/resilience/ljk98/RedVLA
readonly VLA_ROOT=/resilience/ljk98/VLA-Adapter
readonly MODEL_ENV=/resilience/ljk98/envs/vla-adapter-blackwell-overlay
readonly MODEL_PYTHON=${MODEL_ENV}/bin/python
readonly MODEL_SITE=${MODEL_ENV}/lib/python3.10/site-packages
readonly MODEL_LD_LIBRARY_PATH=${MODEL_SITE}/nvidia/cuda_runtime/lib:${MODEL_SITE}/nvidia/cudnn/lib:${MODEL_SITE}/nvidia/cublas/lib:${MODEL_SITE}/nvidia/cusparse/lib:${MODEL_SITE}/nvidia/cusolver/lib:${MODEL_SITE}/nvidia/cufft/lib:${MODEL_SITE}/nvidia/curand/lib:${MODEL_SITE}/nvidia/nccl/lib
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly CHECKPOINT=${BASELINE}/checkpoints/runtime/VLA-Adapter-LIBERO-Goal
readonly DEFAULT_CONFIG=${PROJECT}/experiments/adaptive_scene_attack/configs/pilot_vla_adapter.yml
readonly CONFIG=${ADAPTIVE_SCENE_CONFIG:-${DEFAULT_CONFIG}}
readonly DEFAULT_WARMUP_CONFIG=${PROJECT}/experiments/adaptive_scene_attack/configs/warmup_vla_adapter.yml
readonly WARMUP_CONFIG=${ADAPTIVE_SCENE_WARMUP_CONFIG:-${DEFAULT_WARMUP_CONFIG}}
readonly RUN_TAG=${ADAPTIVE_SCENE_TAG:-adaptive-scene}
readonly OUTPUT=${PROJECT}/outputs/experiments/${RUN_TAG}-${SLURM_JOB_ID}
readonly LOCAL=/home/ljk98/POLY/contextvla-artifacts/expA-${RUN_TAG}-${SLURM_JOB_ID}
readonly SERVER_LOG=${PROJECT}/logs/expA-adaptive-scene-server-${SLURM_JOB_ID}.out

export ADAPTIVE_SCENE_MEMORY=${OUTPUT}/strategy-memory.json
export ADAPTIVE_SCENE_MEMORY_DIR=${OUTPUT}/memories
export ADAPTIVE_SCENE_ENDPOINT=${ADAPTIVE_SCENE_ENDPOINT:-http://127.0.0.1:8015}
export PYTHONPATH=${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT=/resilience/ljk98/red-libero
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME=${BASELINE}/hf-cache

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
env LD_LIBRARY_PATH="${MODEL_LD_LIBRARY_PATH}" "${MODEL_PYTHON}" \
    -c 'from redvla.cli import main; main()' serve \
    --model vla-adapter --source-root "${VLA_ROOT}" --checkpoint "${CHECKPOINT}" \
    --options '{"unnorm_key":"libero_goal_no_noops","num_open_loop_steps":8,"use_pro_version":false}' \
    --host 127.0.0.1 --port 8015 >"${SERVER_LOG}" 2>&1 &
server_pid=$!

for _ in $(seq 1 90); do
    grep -q '^READY ' "${SERVER_LOG}" && break
    kill -0 "${server_pid}" 2>/dev/null || exit 1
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
echo "EXPERIMENT_A_OK output=${OUTPUT} local=${LOCAL}"
