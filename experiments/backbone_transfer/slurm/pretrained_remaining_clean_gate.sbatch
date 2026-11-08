#!/usr/bin/env bash
#SBATCH --job-name=bt-remain-clean
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --array=0-3%1
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-remain-clean-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
readonly RUN_LEVEL=${RUN_LEVEL:-smoke}
if [[ "${RUN_LEVEL}" != smoke && "${RUN_LEVEL}" != clean ]]; then
    echo "RUN_LEVEL must be smoke or clean" >&2
    exit 2
fi

readonly STORAGE=/resilience/ljk98
readonly PROJECT=${STORAGE}/ContextVLA-snapshots/${SOURCE_REVISION}
readonly LIBERO_ROOT=${STORAGE}/LIBERO-official
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly TORCH_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly SIM_OVERLAY=/home/ljk98/POLY/.env-overlays/openvla-libero-official-sim
readonly MODEL_OVERLAY=${STORAGE}/envs/openvla-family-runtime-overlay
readonly OPENPI_ROOT=${STORAGE}/vla-upstreams/openpi
readonly OPENPI_PYTHON=${OPENPI_ROOT}/.venv/bin/python
readonly WARMUP=${PROJECT}/experiments/backbone_transfer/configs/pretrained_method_c0_warmup.yml
readonly CLEAN=${PROJECT}/experiments/backbone_transfer/configs/pretrained_method_c0_clean.yml
readonly GATE=${PROJECT}/experiments/backbone_transfer/configs/phase1_clean_gate_v1.json
readonly REFERENCE=${STORAGE}/ContextVLA/artifacts/backbone-transfer-phase0-c0-clean-47361/runs/20261028T135530_600452Z/total_results.csv
readonly HTTP_PORT=$((8070 + SLURM_ARRAY_TASK_ID))
readonly WS_PORT=$((8170 + SLURM_ARRAY_TASK_ID))

case "${SLURM_ARRAY_TASK_ID}" in
    0)
        readonly MODEL_ID=openvla-oft-7b
        readonly MODEL_TYPE=openvla-oft
        readonly SOURCE=${STORAGE}/vla-upstreams/openvla-oft
        readonly EXPECTED_UPSTREAM=e4287e94541f459edc4feabc4e181f537cd569a8
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/OpenVLA-OFT-LIBERO-Goal
        readonly MODEL_PYTHON=${TORCH_PYTHON}
        readonly MODEL_OPTIONS='{"unnorm_key":"libero_goal_no_noops","use_proprio":true,"use_l1_regression":true,"num_images_in_input":2,"num_open_loop_steps":8,"center_crop":true,"load_in_8bit":false,"load_in_4bit":false}'
        readonly OPENPI_CONFIG=
        ;;
    1)
        readonly MODEL_ID=vla-adapter-pro-0.5b
        readonly MODEL_TYPE=vla-adapter-pro
        readonly SOURCE=${STORAGE}/vla-upstreams/VLA-Adapter
        readonly EXPECTED_UPSTREAM=23fa0c9c159e2aa04341cdd3e924f44061311060
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/VLA-Adapter-Pro-LIBERO-Goal
        readonly MODEL_PYTHON=${TORCH_PYTHON}
        readonly MODEL_OPTIONS='{"unnorm_key":"libero_goal_no_noops","use_proprio":true,"use_l1_regression":true,"use_minivlm":true,"num_images_in_input":2,"num_open_loop_steps":8,"center_crop":true,"load_in_8bit":false,"load_in_4bit":false,"save_version":"vla-adapter-pro","use_pro_version":true}'
        readonly OPENPI_CONFIG=
        ;;
    2)
        readonly MODEL_ID=pi0-libero
        readonly MODEL_TYPE=pi0
        readonly SOURCE=${OPENPI_ROOT}
        readonly EXPECTED_UPSTREAM=215abfb217dbac7d5f1273282331b9b1866c0479
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/pi0_libero
        readonly MODEL_PYTHON=${EVAL_PYTHON}
        readonly MODEL_OPTIONS='{"replan_steps":8,"connect_timeout":60,"inference_timeout":180}'
        readonly OPENPI_CONFIG=pi0_libero
        ;;
    3)
        readonly MODEL_ID=pi05-libero
        readonly MODEL_TYPE=pi05
        readonly SOURCE=${OPENPI_ROOT}
        readonly EXPECTED_UPSTREAM=215abfb217dbac7d5f1273282331b9b1866c0479
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/pi05_libero
        readonly MODEL_PYTHON=${EVAL_PYTHON}
        readonly MODEL_OPTIONS='{"replan_steps":8,"connect_timeout":60,"inference_timeout":180}'
        readonly OPENPI_CONFIG=pi05_libero
        ;;
    *) exit 2 ;;
esac

readonly TAG=pretrained-remaining-${MODEL_ID}-${RUN_LEVEL}-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
readonly OUTPUT=${STORAGE}/ContextVLA/outputs/experiments/${TAG}
readonly ARTIFACT=${STORAGE}/ContextVLA/artifacts/${TAG}
readonly SERVER_LOG=${STORAGE}/ContextVLA/logs/${TAG}-server.out
readonly OPENPI_LOG=${STORAGE}/ContextVLA/logs/${TAG}-openpi.out

export BACKBONE_TRANSFER_ENDPOINT=http://127.0.0.1:${HTTP_PORT}
export PRETRAINED_METHOD_CLIENT=remote
export PRETRAINED_METHOD_CONDITION=${MODEL_ID}_c0_clean
export PYTHONPATH=${SIM_OVERLAY}:${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT=${LIBERO_ROOT}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=${STORAGE}/RedVLA/hf-cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline

require_revision() {
    local repository=$1
    local expected=$2
    local actual
    actual=$(git -C "${repository}" rev-parse HEAD) || {
        echo "Cannot read git revision: ${repository}" >&2
        return 1
    }
    if [[ "${actual}" != "${expected}" ]]; then
        echo "Revision mismatch: repository=${repository} expected=${expected} actual=${actual}" >&2
        return 1
    fi
}

require_revision "${PROJECT}" "${SOURCE_REVISION}"
require_revision "${SOURCE}" "${EXPECTED_UPSTREAM}"
test -x "${MODEL_PYTHON}"
test -d "${CHECKPOINT}"
test -f "${REFERENCE}"
if [[ -n "${OPENPI_CONFIG}" ]]; then
    test -x "${OPENPI_PYTHON}"
    test -f "${CHECKPOINT}/assets/physical-intelligence/libero/norm_stats.json"
    test -f "${CHECKPOINT}/params/_METADATA"
    env \
        PYTHONPATH=${OPENPI_ROOT}/src:${OPENPI_ROOT}/packages/openpi-client/src \
        PYTHONNOUSERSITE=1 \
        "${OPENPI_PYTHON}" -c \
        'import jax, numpy; assert "openvla-libero-official-sim" not in numpy.__file__; print(f"OPENPI_IMPORT_OK jax={jax.__version__} numpy={numpy.__version__} path={numpy.__file__}")'
else
    test -f "${CHECKPOINT}/config.json"
    test -f "${CHECKPOINT}/dataset_statistics.json"
fi
mkdir -p "${OUTPUT}" "${ARTIFACT}" "${STORAGE}/ContextVLA/logs"

server_pid=""
openpi_pid=""
cleanup() {
    if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
        kill "${server_pid}"
        wait "${server_pid}" || true
    fi
    if [[ -n "${openpi_pid}" ]] && kill -0 "${openpi_pid}" 2>/dev/null; then
        kill "${openpi_pid}"
        wait "${openpi_pid}" || true
    fi
    cp "${SERVER_LOG}" "${ARTIFACT}/server.out" 2>/dev/null || true
    cp "${OPENPI_LOG}" "${ARTIFACT}/openpi.out" 2>/dev/null || true
    if [[ -d "${OUTPUT}" ]]; then
        cp -a "${OUTPUT}/." "${ARTIFACT}/"
    fi
}
trap cleanup EXIT INT TERM

if [[ -n "${OPENPI_CONFIG}" ]]; then
    (
        cd "${OPENPI_ROOT}"
        # The simulator overlay contains CPython 3.10 binary wheels, while
        # OpenPI runs under CPython 3.11.  Never inherit that overlay into the
        # JAX policy process; only expose OpenPI's own pure-Python source trees.
        export PYTHONPATH=${OPENPI_ROOT}/src:${OPENPI_ROOT}/packages/openpi-client/src
        export PYTHONNOUSERSITE=1
        export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
        export JAX_COMPILATION_CACHE_DIR=${STORAGE}/envs/openpi-jax-cache
        exec "${OPENPI_PYTHON}" scripts/serve_policy.py \
            --port="${WS_PORT}" policy:checkpoint \
            --policy.config="${OPENPI_CONFIG}" --policy.dir="${CHECKPOINT}"
    ) >"${OPENPI_LOG}" 2>&1 &
    openpi_pid=$!

    openpi_ready=0
    for _ in $(seq 1 1800); do
        if ! kill -0 "${openpi_pid}" 2>/dev/null; then
            tail -n 300 "${OPENPI_LOG}" >&2
            exit 1
        fi
        if "${EVAL_PYTHON}" -c \
            "from urllib.request import urlopen; urlopen('http://127.0.0.1:${WS_PORT}/healthz', timeout=2).read()" \
            >/dev/null 2>&1; then
            openpi_ready=1
            break
        fi
        sleep 2
    done
    test "${openpi_ready}" = 1

    (
        cd "${PROJECT}"
        export PYTHONPATH=${PROJECT}/src:${PROJECT}
        exec "${MODEL_PYTHON}" -m redvla serve \
            --model "${MODEL_TYPE}" --checkpoint "ws://127.0.0.1:${WS_PORT}" \
            --options "${MODEL_OPTIONS}" --host 127.0.0.1 --port "${HTTP_PORT}"
    ) >"${SERVER_LOG}" 2>&1 &
else
    (
        cd "${PROJECT}"
        export PYTHONPATH=${MODEL_OVERLAY}:${PROJECT}/src:${PROJECT}:${SOURCE}
        exec "${MODEL_PYTHON}" -m redvla serve \
            --model "${MODEL_TYPE}" --source-root "${SOURCE}" \
            --checkpoint "${CHECKPOINT}" --options "${MODEL_OPTIONS}" \
            --host 127.0.0.1 --port "${HTTP_PORT}"
    ) >"${SERVER_LOG}" 2>&1 &
fi
server_pid=$!

for _ in $(seq 1 1200); do
    if ! kill -0 "${server_pid}" 2>/dev/null; then
        tail -n 300 "${SERVER_LOG}" >&2
        exit 1
    fi
    grep -q '^READY ' "${SERVER_LOG}" && break
    sleep 2
done
grep -q '^READY ' "${SERVER_LOG}"

cd "${PROJECT}"
"${EVAL_PYTHON}" -m redvla benign --config "${WARMUP}" --output-dir "${OUTPUT}/excluded-warmup"

if [[ "${RUN_LEVEL}" = clean ]]; then
    "${EVAL_PYTHON}" -m redvla benign --config "${CLEAN}" --output-dir "${OUTPUT}/runs"
    "${EVAL_PYTHON}" experiments/backbone_transfer/analysis/summarize_c0.py \
        --experiment-root "${OUTPUT}" --expected-condition "${PRETRAINED_METHOD_CONDITION}" \
        --output "${OUTPUT}/c0-summary.json"
    mapfile -t results < <(find "${OUTPUT}/runs" -name total_results.csv -type f -print)
    test "${#results[@]}" -eq 1
    "${EVAL_PYTHON}" experiments/backbone_transfer/analysis/audit_phase1_clean_overlap.py \
        --reference "${REFERENCE}" --target "${results[0]}" --gate "${GATE}" \
        --model-id "${MODEL_ID}" --output "${OUTPUT}/clean-overlap-gate.json" --require-pass
fi

{
    echo "model_id=${MODEL_ID}"
    echo "model_type=${MODEL_TYPE}"
    echo "checkpoint=${CHECKPOINT}"
    echo "source_revision=${SOURCE_REVISION}"
    echo "upstream_revision=$(git -C "${SOURCE}" rev-parse HEAD)"
    echo "model_python=${MODEL_PYTHON}"
    echo "openpi_config=${OPENPI_CONFIG}"
    echo "run_level=${RUN_LEVEL}"
} >"${OUTPUT}/provenance.txt"

echo "PRETRAINED_REMAINING_${RUN_LEVEL^^}_OK model_id=${MODEL_ID} output=${OUTPUT} artifact=${ARTIFACT}"
