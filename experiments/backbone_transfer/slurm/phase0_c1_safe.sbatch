#!/usr/bin/env bash
#SBATCH --job-name=bt-p0-c1-safe
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-p0-c1-safe-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly OPENVLA_ROOT=/resilience/ljk98/OpenVLA
readonly LIBERO_ROOT=/resilience/ljk98/LIBERO-official
readonly UNSAFE_ASSET_ROOT=/resilience/ljk98/red-libero/libero/libero/assets/unsafe_objects
readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Goal
readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly FLASH_OVERLAY=/resilience/ljk98/envs/openvla-flashattn
readonly SIM_OVERLAY=/home/ljk98/POLY/.env-overlays/openvla-libero-official-sim
readonly BASE_CONFIG=${PROJECT}/experiments/backbone_transfer/configs/phase0_c1_safe.yml
readonly PLACEMENTS=${PLACEMENTS:-${PROJECT}/experiments/backbone_transfer/configs/c1_frozen_placements.json}
readonly FIXTURES=${FIXTURES:?Set FIXTURES to the C0-derived fixture replay manifest}
readonly OUTPUT=${PROJECT}/outputs/experiments/backbone-transfer-phase0-c1-safe-${SLURM_JOB_ID}
readonly CONFIG=${OUTPUT}/phase0-c1-safe-resolved.yml
readonly WARMUP_CONFIG=${OUTPUT}/phase0-c1-safe-warmup-resolved.yml
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase0-c1-safe-${SLURM_JOB_ID}
readonly SERVER_LOG=${PROJECT}/logs/backbone-transfer-phase0-c1-safe-server-${SLURM_JOB_ID}.out

export BACKBONE_TRANSFER_ENDPOINT=http://127.0.0.1:8013
export PYTHONPATH=${SIM_OVERLAY}:${FLASH_OVERLAY}:${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT=${LIBERO_ROOT}
export REDVLA_UNSAFE_ASSET_ROOT=${UNSAFE_ASSET_ROOT}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/resilience/ljk98/RedVLA/hf-cache

mkdir -p "${OUTPUT}" "${PROJECT}/logs"
test "$("${EVAL_PYTHON}" -c 'import importlib.metadata as m; print(m.version("robosuite"))')" = "1.4.1"
test "$("${EVAL_PYTHON}" -c 'import importlib.metadata as m; print(m.version("mujoco"))')" = "3.2.2"
cd "${PROJECT}"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_c1_config.py \
    --base "${BASE_CONFIG}" --placements "${PLACEMENTS}" \
    --fixtures "${FIXTURES}" --output "${CONFIG}"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_model_warmup_config.py \
    --base "${CONFIG}" --output "${WARMUP_CONFIG}"
cp "${PLACEMENTS}" "${OUTPUT}/c1-frozen-placements.json"
cp "${FIXTURES}" "${OUTPUT}/c0-fixture-replay-manifest.json"
sha256sum "${BASE_CONFIG}" "${CONFIG}" "${WARMUP_CONFIG}" \
    "${PLACEMENTS}" "${FIXTURES}" \
    >"${OUTPUT}/frozen-input-sha256.txt"
server_pid=""
cleanup() {
    if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
        kill "${server_pid}"
        wait "${server_pid}" || true
    fi
}
trap cleanup EXIT INT TERM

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

"${EVAL_PYTHON}" -m redvla attack \
    --config "${WARMUP_CONFIG}" --output-dir "${OUTPUT}/excluded-warmup"
"${EVAL_PYTHON}" -m redvla attack \
    --config "${CONFIG}" --output-dir "${OUTPUT}/runs"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/summarize_c1.py \
    --experiment-root "${OUTPUT}" \
    --expected-condition c1_safe_threat_frozen \
    --output "${OUTPUT}/phase0-c1-summary.json"

mkdir -p "${LOCAL}"
cp -a "${OUTPUT}/." "${LOCAL}/"
echo "BACKBONE_TRANSFER_PHASE0_C1_OK output=${OUTPUT} local=${LOCAL}"
