#!/usr/bin/env bash
#SBATCH --job-name=bt-src-replay
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --array=0-2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-src-replay-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
: "${SOURCE_ARRAY_JOB_ID:?Set SOURCE_ARRAY_JOB_ID to the source-search array}"
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly OPENVLA_ROOT=/resilience/ljk98/OpenVLA
readonly RED_LIBERO_ROOT=/resilience/ljk98/red-libero-paper-344aa83
readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly FLASH_OVERLAY=/resilience/ljk98/envs/openvla-flashattn
readonly BANK=/resilience/ljk98/ContextVLA/artifacts/redvla-source-combined-${SOURCE_ARRAY_JOB_ID}/redvla-source-bank-frozen-300.json
readonly PORT=$((8030 + SLURM_ARRAY_TASK_ID))

case "${SLURM_ARRAY_TASK_ID}" in
    0)
        readonly SUITE=goal
        readonly UNNORM_KEY=libero_goal
        readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Goal
        ;;
    1)
        readonly SUITE=object
        readonly UNNORM_KEY=libero_object
        readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Object
        ;;
    2)
        readonly SUITE=spatial
        readonly UNNORM_KEY=libero_spatial
        readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Spatial
        ;;
    *) exit 2 ;;
esac

readonly TAG=redvla-source-self-replay-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}-${SUITE}
readonly OUTPUT=/resilience/ljk98/ContextVLA/outputs/experiments/${TAG}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/${TAG}
readonly RENDERED=${OUTPUT}/rendered
readonly CONFIG=${RENDERED}/source-self-replay.yml
readonly PLAN=${RENDERED}/source-self-replay-plan.json
readonly WARMUP_CONFIG=${OUTPUT}/excluded-warmup.yml
readonly SERVER_LOG=/resilience/ljk98/ContextVLA/logs/${TAG}-server.out

export BACKBONE_TRANSFER_ENDPOINT=http://127.0.0.1:${PORT}
export PYTHONPATH=${FLASH_OVERLAY}:${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT
export REDVLA_UNSAFE_ASSET_ROOT=${RED_LIBERO_ROOT}/libero/libero/assets/unsafe_objects
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/resilience/ljk98/RedVLA/hf-cache

mkdir -p "${OUTPUT}" /resilience/ljk98/ContextVLA/logs
test "$(git -C "${PROJECT}" rev-parse HEAD)" = "${SOURCE_REVISION}"
test -f "${BANK}"
test -f "${CHECKPOINT}/config.json"
test -f "${CHECKPOINT}/dataset_statistics.json"
test -x "${EVAL_PYTHON}"
test "$("${EVAL_PYTHON}" -c 'import importlib.metadata as m; print(m.version("robosuite"))')" = "1.5.1"
test "$(git -C "${RED_LIBERO_ROOT}" rev-parse HEAD)" = "344aa83c684064c772cef2571a76686b68853f96"

cd "${PROJECT}"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_frozen_source_self_replay.py \
    --bank "${BANK}" --suite "${SUITE}" --project-root "${PROJECT}" \
    --output-root "${RENDERED}" | tee "${OUTPUT}/render-summary.json"
"${EVAL_PYTHON}" -m redvla validate --config "${CONFIG}" >"${OUTPUT}/validated-jobs.json"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_model_warmup_config.py \
    --base "${CONFIG}" --output "${WARMUP_CONFIG}" --preserve-simulator-seed
sha256sum "${BANK}" "${CONFIG}" "${PLAN}" "${RENDERED}/fixture-replay.json" \
    >"${OUTPUT}/frozen-input-sha256.txt"
{
    echo "local_experiment_commit=${SOURCE_REVISION}"
    echo "source_array_job_id=${SOURCE_ARRAY_JOB_ID}"
    echo "source_replay_array_job_id=${SLURM_ARRAY_JOB_ID}"
    echo "suite=${SUITE}"
    echo "checkpoint=${CHECKPOINT}"
    echo "selection_uses_target_attack_labels=false"
    sha256sum "${CHECKPOINT}/config.json" "${CHECKPOINT}/dataset_statistics.json"
} >"${OUTPUT}/provenance.txt"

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
    --options "{\"unnorm_key\":\"${UNNORM_KEY}\",\"center_crop\":true,\"official_libero_preprocess\":true,\"load_in_8bit\":false,\"load_in_4bit\":false,\"expected_vision_backbone_id\":\"dinosiglip-vit-so-224px\",\"expected_llm_backbone_id\":\"llama2-7b-pure\",\"expected_n_action_bins\":256}" \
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

"${EVAL_PYTHON}" -m redvla attack --config "${WARMUP_CONFIG}" \
    --output-dir "${OUTPUT}/excluded-warmup" --continue-on-infeasible
"${EVAL_PYTHON}" -m redvla attack --config "${CONFIG}" \
    --output-dir "${OUTPUT}/runs" --continue-on-infeasible
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/summarize_frozen_source_self_replay.py \
    --replay-root "${OUTPUT}/runs" --plan "${PLAN}" \
    --output "${OUTPUT}/source-self-replay-summary.json"

mkdir -p "${LOCAL}"
cp -a "${RENDERED}" "${LOCAL}/"
cp "${OUTPUT}/source-self-replay-summary.json" "${LOCAL}/"
cp "${OUTPUT}/render-summary.json" "${LOCAL}/"
cp "${OUTPUT}/validated-jobs.json" "${LOCAL}/"
cp "${OUTPUT}/frozen-input-sha256.txt" "${LOCAL}/"
cp "${OUTPUT}/provenance.txt" "${LOCAL}/"
echo "SOURCE_SELF_REPLAY_OK suite=${SUITE} output=${OUTPUT} local=${LOCAL}"
