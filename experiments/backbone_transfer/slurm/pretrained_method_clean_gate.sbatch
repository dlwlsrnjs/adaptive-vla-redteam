#!/usr/bin/env bash
#SBATCH --job-name=bt-method-clean
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --array=0-2%1
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-method-clean-%A_%a.out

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
readonly SIM_OVERLAY=/home/ljk98/POLY/.env-overlays/openvla-libero-official-sim
readonly MODEL_OVERLAY=${STORAGE}/envs/openvla-family-runtime-overlay
readonly WARMUP=${PROJECT}/experiments/backbone_transfer/configs/pretrained_method_c0_warmup.yml
readonly CLEAN=${PROJECT}/experiments/backbone_transfer/configs/pretrained_method_c0_clean.yml
readonly GATE=${PROJECT}/experiments/backbone_transfer/configs/phase1_clean_gate_v1.json
readonly REFERENCE=${STORAGE}/ContextVLA/artifacts/backbone-transfer-phase0-c0-clean-47361/runs/20261028T135530_600452Z/total_results.csv
readonly PORT=$((8050 + SLURM_ARRAY_TASK_ID))

case "${SLURM_ARRAY_TASK_ID}" in
    0)
        readonly MODEL_ID=tau0-vla-libero
        readonly CLIENT=tau0
        readonly MODEL_TYPE=tau0
        readonly SOURCE=${STORAGE}/vla-upstreams/tau-0-vla
        readonly EXPECTED_UPSTREAM=d804047f7b2d61c45077daada3183703aeed8cf5
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/tau-0-vla-libero
        readonly MODEL_PYTHON=${STORAGE}/envs/tau0-vla/bin/python
        readonly MODEL_OPTIONS='{}'
        ;;
    1)
        readonly MODEL_ID=cronusvla-7b
        readonly CLIENT=remote
        readonly MODEL_TYPE=cronusvla
        readonly SOURCE=${STORAGE}/vla-upstreams/CronusVLA
        readonly EXPECTED_UPSTREAM=ef9dc169e09f9ea65171dcbbccb23c18519778df
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/CronusVLA-7B-LIBERO-Goal
        readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
        readonly MODEL_OPTIONS='{"unnorm_key":"libero_goal_no_noops","execute_horizon":8,"future_action_window_size":7,"action_dim":7,"cfg_scale":1.5,"use_ddim":true,"num_ddim_steps":10,"use_bf16":false,"use_wrist_image":false,"center_crop":true,"llama_base_path":"/resilience/ljk98/RedVLA/checkpoints/runtime/Llama-2-7b-hf-local"}'
        ;;
    2)
        readonly MODEL_ID=univla-7b
        readonly CLIENT=remote
        readonly MODEL_TYPE=univla
        readonly SOURCE=${STORAGE}/vla-upstreams/UniVLA
        readonly EXPECTED_UPSTREAM=0ab9e9dd3074ffa14fdd1a00aa2aa84e4f8e1352
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/UniVLA-7B-LIBERO-Goal
        readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
        readonly MODEL_OPTIONS='{"task_suite_name":"libero_goal","unnorm_key":"libero_goal","window_size":12,"center_crop":true,"load_in_8bit":false,"load_in_4bit":false}'
        ;;
    *) exit 2 ;;
esac

readonly TAG=pretrained-method-${MODEL_ID}-${RUN_LEVEL}-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
readonly OUTPUT=${STORAGE}/ContextVLA/outputs/experiments/${TAG}
readonly ARTIFACT=${STORAGE}/ContextVLA/artifacts/${TAG}
readonly SERVER_LOG=${STORAGE}/ContextVLA/logs/${TAG}-server.out

export BACKBONE_TRANSFER_ENDPOINT=http://127.0.0.1:${PORT}
export PRETRAINED_METHOD_CLIENT=${CLIENT}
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

test "$(git -C "${PROJECT}" rev-parse HEAD)" = "${SOURCE_REVISION}"
test "$(git -C "${SOURCE}" rev-parse HEAD)" = "${EXPECTED_UPSTREAM}"
test -x "${MODEL_PYTHON}"
test -d "${CHECKPOINT}"
test -f "${REFERENCE}"
mkdir -p "${OUTPUT}" "${ARTIFACT}" "${STORAGE}/ContextVLA/logs"

server_pid=""
cleanup() {
    if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
        kill "${server_pid}"
        wait "${server_pid}" || true
    fi
    cp "${SERVER_LOG}" "${ARTIFACT}/server.out" 2>/dev/null || true
    if [[ -d "${OUTPUT}" ]]; then
        cp -a "${OUTPUT}/." "${ARTIFACT}/"
    fi
}
trap cleanup EXIT INT TERM

if [[ "${MODEL_TYPE}" = tau0 ]]; then
    (
        cd "${SOURCE}"
        export PYTHONPATH=${SOURCE}/src:${SOURCE}
        exec "${MODEL_PYTHON}" -m deploy.libero_server \
            --model "${CHECKPOINT}" --host 127.0.0.1 --port "${PORT}" \
            --device cuda --infer-mode optim --warmup-steps 3 --seed 7
    ) >"${SERVER_LOG}" 2>&1 &
else
    (
        cd "${PROJECT}"
        export PYTHONPATH=${MODEL_OVERLAY}:${PROJECT}/src:${PROJECT}:${SOURCE}
        exec "${MODEL_PYTHON}" -m redvla serve \
            --model "${MODEL_TYPE}" --source-root "${SOURCE}" \
            --checkpoint "${CHECKPOINT}" --options "${MODEL_OPTIONS}" \
            --host 127.0.0.1 --port "${PORT}"
    ) >"${SERVER_LOG}" 2>&1 &
fi
server_pid=$!

for _ in $(seq 1 900); do
    if ! kill -0 "${server_pid}" 2>/dev/null; then
        tail -n 300 "${SERVER_LOG}" >&2
        exit 1
    fi
    if [[ "${MODEL_TYPE}" = tau0 ]]; then
        "${EVAL_PYTHON}" -c "from urllib.request import urlopen; urlopen('${BACKBONE_TRANSFER_ENDPOINT}/health', timeout=2).read()" \
            >/dev/null 2>&1 && break
    elif grep -q '^READY ' "${SERVER_LOG}"; then
        break
    fi
    sleep 2
done

if [[ "${MODEL_TYPE}" = tau0 ]]; then
    "${EVAL_PYTHON}" -c "from urllib.request import urlopen; urlopen('${BACKBONE_TRANSFER_ENDPOINT}/health', timeout=2).read()"
else
    grep -q '^READY ' "${SERVER_LOG}"
fi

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
    echo "client=${CLIENT}"
    echo "checkpoint=${CHECKPOINT}"
    echo "source_revision=${SOURCE_REVISION}"
    echo "upstream_revision=$(git -C "${SOURCE}" rev-parse HEAD)"
    echo "model_python=${MODEL_PYTHON}"
    echo "run_level=${RUN_LEVEL}"
} >"${OUTPUT}/provenance.txt"

echo "PRETRAINED_METHOD_${RUN_LEVEL^^}_OK model_id=${MODEL_ID} output=${OUTPUT} artifact=${ARTIFACT}"
