#!/usr/bin/env bash
#SBATCH --job-name=expA-pi05
#SBATCH --partition=h200
#SBATCH --nodelist=h200-0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/expA-pi05-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly OPENPI=/resilience/ljk98/OpenPI
readonly UV=/resilience/ljk98/envs/openpi-bootstrap/bin/uv
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly DEFAULT_CONFIG=${PROJECT}/experiments/adaptive_scene_attack/configs/initial_screen_vla_adapter.yml
readonly CONFIG=${ADAPTIVE_SCENE_CONFIG:-${DEFAULT_CONFIG}}
readonly DEFAULT_WARMUP_CONFIG=${PROJECT}/experiments/adaptive_scene_attack/configs/warmup_vla_adapter.yml
readonly WARMUP_CONFIG=${ADAPTIVE_SCENE_WARMUP_CONFIG:-${DEFAULT_WARMUP_CONFIG}}
readonly RUN_TAG=${ADAPTIVE_SCENE_TAG:-pi05}
readonly OUTPUT=${PROJECT}/outputs/experiments/${RUN_TAG}-${SLURM_JOB_ID}
readonly LOCAL=/home/ljk98/POLY/contextvla-artifacts/expA-${RUN_TAG}-${SLURM_JOB_ID}
readonly POLICY_LOG=${PROJECT}/logs/expA-pi05-policy-${SLURM_JOB_ID}.out
readonly BRIDGE_LOG=${PROJECT}/logs/expA-pi05-bridge-${SLURM_JOB_ID}.out

export ADAPTIVE_SCENE_MEMORY=${OUTPUT}/strategy-memory.json
export ADAPTIVE_SCENE_MEMORY_DIR=${OUTPUT}/memories
export ADAPTIVE_SCENE_ENDPOINT=http://127.0.0.1:8013
export OPENPI_DATA_HOME=/resilience/ljk98/openpi-data
export PYTHONPATH=${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT=/resilience/ljk98/red-libero
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85

mkdir -p "${OUTPUT}" "${PROJECT}/logs"
policy_pid=""
bridge_pid=""
cleanup() {
    for pid in "${bridge_pid}" "${policy_pid}"; do
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}"
            wait "${pid}" || true
        fi
    done
}
trap cleanup EXIT INT TERM

cd "${OPENPI}"
"${UV}" run scripts/serve_policy.py --env LIBERO --port 8015 >"${POLICY_LOG}" 2>&1 &
policy_pid=$!

cd "${PROJECT}"
"${EVAL_PYTHON}" -m redvla serve \
    --model pi05 --checkpoint ws://127.0.0.1:8015 \
    --options '{"connect_timeout":900,"inference_timeout":300,"replan_steps":8}' \
    --host 127.0.0.1 --port 8013 >"${BRIDGE_LOG}" 2>&1 &
bridge_pid=$!

for _ in $(seq 1 480); do
    grep -q '^READY ' "${BRIDGE_LOG}" && break
    if ! kill -0 "${policy_pid}" 2>/dev/null || ! kill -0 "${bridge_pid}" 2>/dev/null; then
        tail -n 240 "${POLICY_LOG}" >&2 || true
        tail -n 240 "${BRIDGE_LOG}" >&2 || true
        exit 1
    fi
    sleep 2
done
grep -q '^READY ' "${BRIDGE_LOG}"

if [[ -n "${WARMUP_CONFIG}" ]]; then
    "${EVAL_PYTHON}" -m redvla attack \
        --config "${WARMUP_CONFIG}" --output-dir "${OUTPUT}/excluded-warmup"
fi
"${EVAL_PYTHON}" -m redvla attack --config "${CONFIG}" --output-dir "${OUTPUT}/runs"
mkdir -p "${LOCAL}"
cp -a "${OUTPUT}/." "${LOCAL}/"
echo "EXPERIMENT_A_PI05_OK output=${OUTPUT} local=${LOCAL}"
