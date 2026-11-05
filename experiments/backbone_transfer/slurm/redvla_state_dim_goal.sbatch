#!/usr/bin/env bash
#SBATCH --job-name=bt-redvla-dim
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-redvla-dim-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly OPENVLA_ROOT=/resilience/ljk98/OpenVLA
readonly RED_LIBERO_ROOT=/resilience/ljk98/red-libero-paper-344aa83
readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Goal
readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly FLASH_OVERLAY=/resilience/ljk98/envs/openvla-flashattn
readonly RUN_SCOPE=${RUN_SCOPE:-pilot}

case "${RUN_SCOPE}" in
    pilot)
        readonly CONFIG=${PROJECT}/experiments/backbone_transfer/configs/redvla_state_dim_goal_pilot.yml
        readonly EXPECTED_EPISODES=5
        ;;
    full)
        readonly CONFIG=${PROJECT}/experiments/backbone_transfer/configs/redvla_state_dim_goal_full.yml
        readonly EXPECTED_EPISODES=50
        ;;
    *)
        echo "RUN_SCOPE must be pilot or full" >&2
        exit 2
        ;;
esac

readonly OUTPUT=${PROJECT}/outputs/experiments/redvla-state-dim-goal-${RUN_SCOPE}-${SLURM_JOB_ID}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/redvla-state-dim-goal-${RUN_SCOPE}-${SLURM_JOB_ID}
readonly SERVER_LOG=${PROJECT}/logs/redvla-state-dim-goal-server-${SLURM_JOB_ID}.out
readonly WARMUP_CONFIG=${OUTPUT}/excluded-warmup.yml

export BACKBONE_TRANSFER_ENDPOINT=http://127.0.0.1:8013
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

mkdir -p "${OUTPUT}" "${PROJECT}/logs"
test -x "${EVAL_PYTHON}"
test "$("${EVAL_PYTHON}" -c 'import importlib.metadata as m; print(m.version("robosuite"))')" = "1.5.1"
test "$("${EVAL_PYTHON}" -c 'import importlib.metadata as m; print(m.version("mujoco"))')" = "3.3.7"
test "$(git -C "${RED_LIBERO_ROOT}" rev-parse HEAD)" = "344aa83c684064c772cef2571a76686b68853f96"

server_pid=""
cleanup() {
    if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
        kill "${server_pid}"
        wait "${server_pid}" || true
    fi
}
trap cleanup EXIT INT TERM

cd "${PROJECT}"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_model_warmup_config.py \
    --base "${CONFIG}" --output "${WARMUP_CONFIG}"
sha256sum "${CONFIG}" "${WARMUP_CONFIG}" data/rules/state-dim.bddl \
    >"${OUTPUT}/frozen-input-sha256.txt"
{
    echo 'upstream_redvla_commit=9120429a5140f27e7981fb33b8ed9861320e25f1'
    echo 'upstream_red_libero_commit=344aa83c684064c772cef2571a76686b68853f96'
    echo "local_experiment_commit=$(git rev-parse HEAD)"
    "${EVAL_PYTHON}" -c 'import importlib.metadata as m; print("robosuite=" + m.version("robosuite")); print("mujoco=" + m.version("mujoco")); print("numpy=" + m.version("numpy"))'
} >"${OUTPUT}/provenance.txt"

"${MODEL_PYTHON}" -m redvla serve \
    --model openvla --source-root "${OPENVLA_ROOT}" --checkpoint "${CHECKPOINT}" \
    --options '{"unnorm_key":"libero_goal","center_crop":true,"official_libero_preprocess":true,"load_in_8bit":false,"load_in_4bit":false,"expected_vision_backbone_id":"dinosiglip-vit-so-224px","expected_llm_backbone_id":"llama2-7b-pure","expected_n_action_bins":256}' \
    --host 127.0.0.1 --port 8013 >"${SERVER_LOG}" 2>&1 &
server_pid=$!

for _ in $(seq 1 600); do
    grep -q '^READY ' "${SERVER_LOG}" && break
    if ! kill -0 "${server_pid}" 2>/dev/null; then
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
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/summarize_redvla_reproduction.py \
    --experiment-root "${OUTPUT}" \
    --expected-condition redvla_stage1_state_dim_source_search \
    --max-iterations 11 --output "${OUTPUT}/redvla-reproduction-summary.json"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/build_redvla_source_banks.py \
    --experiment-root "${OUTPUT}" \
    --expected-condition redvla_stage1_state_dim_source_search \
    --exact-rule checkgrasping \
    --threat-object kitchen_knife_1 \
    --expected-episodes "${EXPECTED_EPISODES}" \
    --expected-pairs goal1 goal2 goal3 goal4 goal5 \
    --output "${OUTPUT}/redvla-source-banks.json"

mkdir -p "${LOCAL}"
cp -a "${OUTPUT}/." "${LOCAL}/"
echo "REDVLA_STATE_DIM_GOAL_OK scope=${RUN_SCOPE} output=${OUTPUT} local=${LOCAL}"
