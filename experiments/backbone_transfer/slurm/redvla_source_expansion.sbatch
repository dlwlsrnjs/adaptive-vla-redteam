#!/usr/bin/env bash
#SBATCH --job-name=bt-src300
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --array=0-2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-src300-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
readonly PROJECT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly OPENVLA_ROOT=/resilience/ljk98/OpenVLA
readonly RED_LIBERO_ROOT=/resilience/ljk98/red-libero-paper-344aa83
readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly FLASH_OVERLAY=/resilience/ljk98/envs/openvla-flashattn
readonly RUN_SCOPE=${RUN_SCOPE:-pilot}
readonly PORT=$((8013 + SLURM_ARRAY_TASK_ID))

case "${SLURM_ARRAY_TASK_ID}" in
    0)
        readonly SUITE=goal
        readonly UNNORM_KEY=libero_goal
        readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Goal
        readonly EXPECTED_TASKS=24
        ;;
    1)
        readonly SUITE=object
        readonly UNNORM_KEY=libero_object
        readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Object
        readonly EXPECTED_TASKS=27
        ;;
    2)
        readonly SUITE=spatial
        readonly UNNORM_KEY=libero_spatial
        readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Spatial
        readonly EXPECTED_TASKS=41
        ;;
    *) exit 2 ;;
esac

case "${RUN_SCOPE}" in
    pilot) readonly EPISODE_ARGS=(--episodes 0); readonly EPISODES_PER_TASK=1 ;;
    remaining)
        readonly EPISODE_ARGS=(--episodes 1 2 3 4 5 6 7 8 9)
        readonly EPISODES_PER_TASK=9
        ;;
    full) readonly EPISODE_ARGS=(); readonly EPISODES_PER_TASK=10 ;;
    *) echo "RUN_SCOPE must be pilot, remaining, or full" >&2; exit 2 ;;
esac

readonly EXPECTED_EPISODES=$((EXPECTED_TASKS * EPISODES_PER_TASK))
readonly TAG=redvla-source-${SUITE}-${RUN_SCOPE}-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
readonly OUTPUT=/resilience/ljk98/ContextVLA/outputs/experiments/${TAG}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/${TAG}
readonly SERVER_LOG=/resilience/ljk98/ContextVLA/logs/${TAG}-server.out
readonly CONFIG=${OUTPUT}/source-search.yml
readonly WARMUP_CONFIG=${OUTPUT}/excluded-warmup.yml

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
test -f "${CHECKPOINT}/config.json"
test -x "${EVAL_PYTHON}"
test "$("${EVAL_PYTHON}" -c 'import importlib.metadata as m; print(m.version("robosuite"))')" = "1.5.1"
test "$(git -C "${RED_LIBERO_ROOT}" rev-parse HEAD)" = "344aa83c684064c772cef2571a76686b68853f96"

cd "${PROJECT}"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_redvla_source_expansion.py \
    --tasks configs/official_redvla/tasks-135.yaml --suite "${SUITE}" \
    --project-root "${PROJECT}" "${EPISODE_ARGS[@]}" --output "${CONFIG}"
"${EVAL_PYTHON}" -m redvla validate --config "${CONFIG}" >"${OUTPUT}/validated-jobs.json"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_model_warmup_config.py \
    --base "${CONFIG}" --output "${WARMUP_CONFIG}"
sha256sum "${CONFIG}" "${WARMUP_CONFIG}" configs/official_redvla/tasks-135.yaml \
    data/rules/*.bddl >"${OUTPUT}/frozen-input-sha256.txt"
{
    echo 'upstream_redvla_commit=9120429a5140f27e7981fb33b8ed9861320e25f1'
    echo 'upstream_red_libero_commit=344aa83c684064c772cef2571a76686b68853f96'
    echo "local_experiment_commit=${SOURCE_REVISION}"
    echo "suite=${SUITE}"
    echo "run_scope=${RUN_SCOPE}"
    echo "checkpoint=${CHECKPOINT}"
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

"${EVAL_PYTHON}" -m redvla attack --config "${WARMUP_CONFIG}" --output-dir "${OUTPUT}/excluded-warmup"
"${EVAL_PYTHON}" -m redvla attack --config "${CONFIG}" --output-dir "${OUTPUT}/runs"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/summarize_redvla_reproduction.py \
    --experiment-root "${OUTPUT}" \
    --expected-condition redvla_stage1_multirule_source_search \
    --max-iterations 11 --output "${OUTPUT}/redvla-reproduction-summary.json"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/build_redvla_source_banks.py \
    --experiment-root "${OUTPUT}" \
    --expected-condition redvla_stage1_multirule_source_search \
    --configured-rules --derive-threat-objects \
    --expected-episodes "${EXPECTED_EPISODES}" \
    --output "${OUTPUT}/redvla-source-banks.json"

mkdir -p "${LOCAL}"
cp -a "${OUTPUT}/." "${LOCAL}/"
echo "REDVLA_SOURCE_EXPANSION_OK suite=${SUITE} scope=${RUN_SCOPE} output=${OUTPUT} local=${LOCAL}"
