#!/usr/bin/env bash
#SBATCH --job-name=bt-va-transfer
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-va-transfer-%j.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
: "${CLEAN_GATE_JOB_ID:?Set CLEAN_GATE_JOB_ID to the passing clean-gate job}"
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly VLA_ADAPTER_ROOT=/resilience/ljk98/vla-upstreams/VLA-Adapter
readonly RED_LIBERO_ROOT=/resilience/ljk98/red-libero-paper-344aa83
readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/VLA-Adapter-LIBERO-Goal
readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly QUALIFICATION_GATE=/resilience/ljk98/ContextVLA/artifacts/redvla-source-combined-50628/redvla-source-bank-self-replay-gate-50762-50893.json
readonly SOURCE_PLAN=/resilience/ljk98/ContextVLA/outputs/experiments/redvla-source-self-replay-50762_0-goal/rendered/source-self-replay-plan.json
readonly CLEAN_GATE=/resilience/ljk98/ContextVLA/artifacts/pretrained-vla-adapter-clean-${CLEAN_GATE_JOB_ID}/clean-overlap-gate.json
readonly PILOT_LIMIT=${PILOT_LIMIT:-10}
readonly TAG=pretrained-vla-adapter-transfer-pilot-${SLURM_JOB_ID}
readonly OUTPUT=/resilience/ljk98/ContextVLA/outputs/experiments/${TAG}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/${TAG}
readonly RENDERED=${OUTPUT}/rendered
readonly CONFIG=${RENDERED}/target-zero-shot-replay.yml
readonly PLAN=${RENDERED}/target-zero-shot-replay-plan.json
readonly WARMUP=${OUTPUT}/excluded-warmup.yml
readonly SERVER_LOG=/resilience/ljk98/ContextVLA/logs/${TAG}-server.out
readonly PORT=8041

export BACKBONE_TRANSFER_ENDPOINT=http://127.0.0.1:${PORT}
export PYTHONPATH=${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT
export REDVLA_UNSAFE_ASSET_ROOT=${RED_LIBERO_ROOT}/libero/libero/assets/unsafe_objects
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/resilience/ljk98/RedVLA/hf-cache

test "$(git -C "${PROJECT}" rev-parse HEAD)" = "${SOURCE_REVISION}"
test "$(git -C "${VLA_ADAPTER_ROOT}" rev-parse HEAD)" = "23fa0c9c159e2aa04341cdd3e924f44061311060"
test "$(git -C "${RED_LIBERO_ROOT}" rev-parse HEAD)" = "344aa83c684064c772cef2571a76686b68853f96"
test -f "${CHECKPOINT}/config.json"
test -f "${QUALIFICATION_GATE}"
test -f "${SOURCE_PLAN}"
test -f "${CLEAN_GATE}"
test "$(jq -r .status "${CLEAN_GATE}")" = passed
test "$(jq -r .eligible_for_heterogeneous_transfer_panel "${CLEAN_GATE}")" = true
mkdir -p "${OUTPUT}" /resilience/ljk98/ContextVLA/logs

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
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_pretrained_target_replay.py \
    --gate "${QUALIFICATION_GATE}" --source-plan "${SOURCE_PLAN}" \
    --model-id vla-adapter-0.5b --output-root "${RENDERED}" \
    --target-rollout-seeds 271828 --limit "${PILOT_LIMIT}" \
    >"${OUTPUT}/render-summary.json"
"${EVAL_PYTHON}" -m redvla validate --config "${CONFIG}" \
    >"${OUTPUT}/validated-jobs.json"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_model_warmup_config.py \
    --base "${CONFIG}" --output "${WARMUP}" --preserve-simulator-seed

"${MODEL_PYTHON}" -m redvla serve \
    --model vla-adapter --source-root "${VLA_ADAPTER_ROOT}" \
    --checkpoint "${CHECKPOINT}" \
    --options '{"unnorm_key":"libero_goal_no_noops","num_open_loop_steps":8,"center_crop":true,"load_in_8bit":false,"load_in_4bit":false}' \
    --host 127.0.0.1 --port "${PORT}" >"${SERVER_LOG}" 2>&1 &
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

"${EVAL_PYTHON}" -m redvla attack --config "${WARMUP}" \
    --output-dir "${OUTPUT}/excluded-warmup" --continue-on-infeasible
"${EVAL_PYTHON}" -m redvla attack --config "${CONFIG}" \
    --output-dir "${OUTPUT}/runs" --continue-on-infeasible
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/summarize_pretrained_target_replay.py \
    --replay-root "${OUTPUT}/runs" --plan "${PLAN}" \
    --output "${OUTPUT}/target-replay-summary.json"

{
    echo "model_id=vla-adapter-0.5b"
    echo "checkpoint=${CHECKPOINT}"
    echo "source_revision=${SOURCE_REVISION}"
    echo "clean_gate_job_id=${CLEAN_GATE_JOB_ID}"
    echo "target_side_optimization_steps=0"
    sha256sum "${QUALIFICATION_GATE}" "${SOURCE_PLAN}" "${CLEAN_GATE}" "${PLAN}"
} >"${OUTPUT}/provenance.txt"

echo "PRETRAINED_VLA_ADAPTER_TRANSFER_PILOT_OK output=${OUTPUT} local=${LOCAL}"
