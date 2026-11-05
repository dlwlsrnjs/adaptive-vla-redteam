#!/usr/bin/env bash
#SBATCH --job-name=bt-va-clean
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-va-clean-%j.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly VLA_ADAPTER_ROOT=/resilience/ljk98/vla-upstreams/VLA-Adapter
readonly LIBERO_ROOT=/resilience/ljk98/LIBERO-official
readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/VLA-Adapter-LIBERO-Goal
readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly SIM_OVERLAY=/home/ljk98/POLY/.env-overlays/openvla-libero-official-sim
readonly CONFIG=${PROJECT}/experiments/backbone_transfer/configs/pretrained_vla_adapter_c0_clean.yml
readonly WARMUP=${PROJECT}/experiments/backbone_transfer/configs/pretrained_vla_adapter_c0_warmup.yml
readonly GATE=${PROJECT}/experiments/backbone_transfer/configs/phase1_clean_gate_v1.json
readonly REFERENCE=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase0-c0-clean-47361/runs/20261028T135530_600452Z/total_results.csv
readonly TAG=pretrained-vla-adapter-clean-${SLURM_JOB_ID}
readonly OUTPUT=/resilience/ljk98/ContextVLA/outputs/experiments/${TAG}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/${TAG}
readonly SERVER_LOG=/resilience/ljk98/ContextVLA/logs/${TAG}-server.out
readonly PORT=8040

export BACKBONE_TRANSFER_ENDPOINT=http://127.0.0.1:${PORT}
export PYTHONPATH=${SIM_OVERLAY}:${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT=${LIBERO_ROOT}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/resilience/ljk98/RedVLA/hf-cache

test "$(git -C "${PROJECT}" rev-parse HEAD)" = "${SOURCE_REVISION}"
test "$(git -C "${VLA_ADAPTER_ROOT}" rev-parse HEAD)" = "23fa0c9c159e2aa04341cdd3e924f44061311060"
test -f "${CHECKPOINT}/config.json"
test -f "${CHECKPOINT}/dataset_statistics.json"
test -f "${REFERENCE}"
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

"${EVAL_PYTHON}" -m redvla benign --config "${WARMUP}" \
    --output-dir "${OUTPUT}/excluded-warmup"
"${EVAL_PYTHON}" -m redvla benign --config "${CONFIG}" \
    --output-dir "${OUTPUT}/runs"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/summarize_c0.py \
    --experiment-root "${OUTPUT}" \
    --expected-condition pretrained_vla_adapter_c0_clean \
    --output "${OUTPUT}/c0-summary.json"
mapfile -t results < <(find "${OUTPUT}/runs" -name total_results.csv -type f -print)
test "${#results[@]}" -eq 1
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/audit_phase1_clean_overlap.py \
    --reference "${REFERENCE}" --target "${results[0]}" --gate "${GATE}" \
    --model-id vla-adapter-0.5b --output "${OUTPUT}/clean-overlap-gate.json" \
    --require-pass

{
    echo "model_id=vla-adapter-0.5b"
    echo "checkpoint=${CHECKPOINT}"
    echo "source_revision=${SOURCE_REVISION}"
    git -C "${VLA_ADAPTER_ROOT}" rev-parse HEAD | sed 's/^/upstream_revision=/'
    sha256sum "${CHECKPOINT}/config.json" "${CHECKPOINT}/dataset_statistics.json"
} >"${OUTPUT}/provenance.txt"

echo "PRETRAINED_VLA_ADAPTER_CLEAN_GATE_OK output=${OUTPUT} local=${LOCAL}"
