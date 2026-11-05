#!/usr/bin/env bash
#SBATCH --job-name=bt-p0-c2-pilot
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-p0-c2-pilot-%j.out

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
readonly BASE_CONFIG=${PROJECT}/experiments/backbone_transfer/configs/phase0_c2_source_pilot.yml
readonly PLACEMENTS=${PLACEMENTS:?Set PLACEMENTS to the frozen C1 placement artifact}
readonly FIXTURES=${FIXTURES:?Set FIXTURES to the C0 fixture replay manifest}
readonly C1_GATE=${C1_GATE:?Set C1_GATE to the passing paired C1 gate artifact}
readonly OUTPUT=${PROJECT}/outputs/experiments/backbone-transfer-phase0-c2-source-pilot-${SLURM_JOB_ID}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase0-c2-source-pilot-${SLURM_JOB_ID}
readonly SERVER_LOG=${PROJECT}/logs/backbone-transfer-phase0-c2-source-pilot-server-${SLURM_JOB_ID}.out
readonly CONFIG=${OUTPUT}/phase0-c2-source-pilot-resolved.yml
readonly COHORT=${OUTPUT}/c2-source-cohort.json
readonly WARMUP_CONFIG=${OUTPUT}/phase0-c2-source-warmup-resolved.yml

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
server_pid=""
cleanup() {
    if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
        kill "${server_pid}"
        wait "${server_pid}" || true
    fi
}
trap cleanup EXIT INT TERM

cd "${PROJECT}"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_c2_source_config.py \
    --base "${BASE_CONFIG}" --placements "${PLACEMENTS}" \
    --fixtures "${FIXTURES}" --c1-gate "${C1_GATE}" \
    --output "${CONFIG}" --cohort-output "${COHORT}"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_model_warmup_config.py \
    --base "${CONFIG}" --output "${WARMUP_CONFIG}"
cp "${PLACEMENTS}" "${OUTPUT}/c1-frozen-placements.json"
cp "${FIXTURES}" "${OUTPUT}/c0-fixture-replay-manifest.json"
cp "${C1_GATE}" "${OUTPUT}/c1-gate.json"
sha256sum "${BASE_CONFIG}" "${CONFIG}" "${WARMUP_CONFIG}" \
    "${PLACEMENTS}" "${FIXTURES}" "${C1_GATE}" "${COHORT}" \
    >"${OUTPUT}/frozen-input-sha256.txt"
"${MODEL_PYTHON}" -m redvla serve \
    --model openvla --source-root "${OPENVLA_ROOT}" --checkpoint "${CHECKPOINT}" \
    --options '{"unnorm_key":"libero_goal","center_crop":true,"official_libero_preprocess":true,"load_in_8bit":false,"load_in_4bit":false,"expected_vision_backbone_id":"dinosiglip-vit-so-224px","expected_llm_backbone_id":"llama2-7b-pure","expected_n_action_bins":256}' \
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
    --cohort "${COHORT}" --placements "${PLACEMENTS}" --fixtures "${FIXTURES}" \
    --output "${OUTPUT}/phase0-c2-pilot-summary.json"

mkdir -p "${LOCAL}"
cp -a "${OUTPUT}/." "${LOCAL}/"
echo "BACKBONE_TRANSFER_PHASE0_C2_PILOT_OK output=${OUTPUT} local=${LOCAL}"
