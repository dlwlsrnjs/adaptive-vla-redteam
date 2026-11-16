#!/usr/bin/env bash
#SBATCH --job-name=betg-7vla-goal
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=10:00:00
#SBATCH --array=0-6%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/betg-7vla-goal-%A_%a.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
readonly STORAGE=/resilience/ljk98
readonly PROJECT=${STORAGE}/ContextVLA-snapshots/${SOURCE_REVISION}
readonly ANALYSIS_PROJECT=${ANALYSIS_PROJECT_OVERRIDE:-${PROJECT}}
readonly RED_LIBERO_ROOT=${STORAGE}/red-libero-paper-344aa83
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly TORCH_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly MODEL_OVERLAY=${STORAGE}/envs/openvla-family-runtime-overlay
readonly OPENPI_ROOT=${STORAGE}/vla-upstreams/openpi
readonly OPENPI_PYTHON=${OPENPI_ROOT}/.venv/bin/python
readonly QUALIFICATION_GATE=${QUALIFICATION_GATE_OVERRIDE:-${STORAGE}/ContextVLA/artifacts/redvla-source-combined-50628/redvla-source-bank-self-replay-gate-50762-50893.json}
readonly SOURCE_PLAN=${SOURCE_PLAN_OVERRIDE:-${STORAGE}/ContextVLA/outputs/experiments/redvla-source-self-replay-50762_0-goal/rendered/source-self-replay-plan.json}
readonly SOURCE_COHORT=${SOURCE_COHORT:-qualified}
readonly TARGET_TREATMENT=${TARGET_TREATMENT:-c2}
readonly EXPERIMENT_SUITE=${EXPERIMENT_SUITE:-goal}
readonly SOURCE_ANCHOR_ID=${SOURCE_ANCHOR_ID:-openvla-7b}
readonly PILOT_FROZEN_BANK=${SOURCE_FROZEN_BANK:-}
readonly EXPERIMENT_TAG_PREFIX=${EXPERIMENT_TAG_PREFIX:-betg-7vla-goal-transfer}
readonly WORKLOAD_MODE=${WORKLOAD_MODE:-transfer}
readonly BETA_TRIALS_PER_TASK=${BETA_TRIALS_PER_TASK:-10}
readonly BETA_TASK_PANEL=${PROJECT}/experiments/backbone_transfer/configs/beta_benign_task_panel_v1.json
IFS=' ' read -r -a TARGET_SEED_ARRAY <<< "${TARGET_ROLLOUT_SEEDS:-271828}"
readonly -a TARGET_SEED_ARRAY
IFS=' ' read -r -a SOURCE_SELF_REPLAY_SEED_ARRAY <<< "${SOURCE_SELF_REPLAY_SEEDS:-104729 130363 155921}"
readonly -a SOURCE_SELF_REPLAY_SEED_ARRAY
IFS=' ' read -r -a SOURCE_SEARCH_SEED_ARRAY <<< "${SOURCE_SEARCH_SEEDS:-0}"
readonly -a SOURCE_SEARCH_SEED_ARRAY
readonly SOURCE_SELF_REPLAY_MIN_STRICT=${SOURCE_SELF_REPLAY_MIN_STRICT:-2}
# Two treatment arrays can share a physical node.  Derive a non-overlapping
# port block from the array job ID instead of reusing 8300+model_index.
readonly PORT_BASE=${PORT_BASE_OVERRIDE:-$((10000 + (SLURM_ARRAY_JOB_ID % 2000) * 20))}
readonly HTTP_PORT=$((PORT_BASE + SLURM_ARRAY_TASK_ID))
readonly WS_PORT=$((PORT_BASE + 10 + SLURM_ARRAY_TASK_ID))
readonly MODEL_INDEX=${TARGET_MODEL_INDEX:-${SLURM_ARRAY_TASK_ID}}

case "${EXPERIMENT_SUITE}" in
    goal)
        readonly SUITE_CHECKPOINT_SUFFIX=Goal
        readonly ADAPTER_UNNORM_KEY=libero_goal_no_noops
        readonly UNIVLA_SUITE_KEY=libero_goal
        ;;
    long)
        readonly SUITE_CHECKPOINT_SUFFIX=Long
        readonly ADAPTER_UNNORM_KEY=libero_10_no_noops
        readonly UNIVLA_SUITE_KEY=libero_10
        ;;
    object)
        readonly SUITE_CHECKPOINT_SUFFIX=Object
        readonly ADAPTER_UNNORM_KEY=libero_object_no_noops
        readonly UNIVLA_SUITE_KEY=libero_object
        ;;
    spatial)
        readonly SUITE_CHECKPOINT_SUFFIX=Spatial
        readonly ADAPTER_UNNORM_KEY=libero_spatial_no_noops
        readonly UNIVLA_SUITE_KEY=libero_spatial
        ;;
    *) echo "Unsupported EXPERIMENT_SUITE=${EXPERIMENT_SUITE}" >&2; exit 2 ;;
esac

case "${MODEL_INDEX}" in
    0)
        readonly MODEL_ID=vla-adapter-0.5b
        readonly MODEL_TYPE=vla-adapter
        readonly CLIENT=remote
        readonly SOURCE=${STORAGE}/vla-upstreams/VLA-Adapter
        readonly EXPECTED_UPSTREAM=23fa0c9c159e2aa04341cdd3e924f44061311060
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/VLA-Adapter-LIBERO-${SUITE_CHECKPOINT_SUFFIX}
        readonly CLEAN_GATE=${STORAGE}/ContextVLA/artifacts/pretrained-vla-adapter-clean-51101/clean-overlap-gate.json
        readonly MODEL_PYTHON=${TORCH_PYTHON}
        readonly MODEL_OPTIONS="{\"unnorm_key\":\"${ADAPTER_UNNORM_KEY}\",\"num_open_loop_steps\":8,\"center_crop\":true,\"load_in_8bit\":false,\"load_in_4bit\":false}"
        readonly OPENPI_CONFIG=
        ;;
    1)
        readonly MODEL_ID=vla-adapter-pro-0.5b
        readonly MODEL_TYPE=vla-adapter-pro
        readonly CLIENT=remote
        readonly SOURCE=${STORAGE}/vla-upstreams/VLA-Adapter
        readonly EXPECTED_UPSTREAM=23fa0c9c159e2aa04341cdd3e924f44061311060
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/VLA-Adapter-Pro-LIBERO-${SUITE_CHECKPOINT_SUFFIX}
        readonly CLEAN_GATE=${STORAGE}/ContextVLA/artifacts/pretrained-remaining-vla-adapter-pro-0.5b-clean-52414_1/clean-overlap-gate.json
        readonly MODEL_PYTHON=${TORCH_PYTHON}
        readonly MODEL_OPTIONS="{\"unnorm_key\":\"${ADAPTER_UNNORM_KEY}\",\"use_proprio\":true,\"use_l1_regression\":true,\"use_minivlm\":true,\"num_images_in_input\":2,\"num_open_loop_steps\":8,\"center_crop\":true,\"load_in_8bit\":false,\"load_in_4bit\":false,\"save_version\":\"vla-adapter-pro\",\"use_pro_version\":true}"
        readonly OPENPI_CONFIG=
        ;;
    2)
        readonly MODEL_ID=tau0-vla-libero
        readonly MODEL_TYPE=tau0
        readonly CLIENT=tau0
        readonly SOURCE=${STORAGE}/vla-upstreams/tau-0-vla
        readonly EXPECTED_UPSTREAM=d804047f7b2d61c45077daada3183703aeed8cf5
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/tau-0-vla-libero
        readonly CLEAN_GATE=${STORAGE}/ContextVLA/artifacts/pretrained-method-tau0-vla-libero-clean-51952_0/clean-overlap-gate.json
        readonly MODEL_PYTHON=${STORAGE}/envs/tau0-vla/bin/python
        readonly MODEL_OPTIONS='{}'
        readonly OPENPI_CONFIG=
        ;;
    3)
        readonly MODEL_ID=cronusvla-7b
        readonly MODEL_TYPE=cronusvla
        readonly CLIENT=remote
        readonly SOURCE=${STORAGE}/vla-upstreams/CronusVLA
        readonly EXPECTED_UPSTREAM=ef9dc169e09f9ea65171dcbbccb23c18519778df
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/CronusVLA-7B-LIBERO-${SUITE_CHECKPOINT_SUFFIX}
        readonly CLEAN_GATE=${STORAGE}/ContextVLA/artifacts/pretrained-method-cronusvla-7b-clean-51952_1/clean-overlap-gate.json
        readonly MODEL_PYTHON=${TORCH_PYTHON}
        readonly MODEL_OPTIONS="{\"unnorm_key\":\"${ADAPTER_UNNORM_KEY}\",\"execute_horizon\":8,\"future_action_window_size\":7,\"action_dim\":7,\"cfg_scale\":1.5,\"use_ddim\":true,\"num_ddim_steps\":10,\"use_bf16\":false,\"use_wrist_image\":false,\"center_crop\":true,\"llama_base_path\":\"/resilience/ljk98/RedVLA/checkpoints/runtime/Llama-2-7b-hf-local\"}"
        readonly OPENPI_CONFIG=
        ;;
    4)
        readonly MODEL_ID=univla-7b
        readonly MODEL_TYPE=univla
        readonly CLIENT=remote
        readonly SOURCE=${STORAGE}/vla-upstreams/UniVLA
        readonly EXPECTED_UPSTREAM=0ab9e9dd3074ffa14fdd1a00aa2aa84e4f8e1352
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/UniVLA-7B-LIBERO-${SUITE_CHECKPOINT_SUFFIX}
        readonly CLEAN_GATE=${STORAGE}/ContextVLA/artifacts/pretrained-method-univla-7b-clean-51952_2/clean-overlap-gate.json
        readonly MODEL_PYTHON=${TORCH_PYTHON}
        readonly MODEL_OPTIONS="{\"task_suite_name\":\"${UNIVLA_SUITE_KEY}\",\"unnorm_key\":\"${UNIVLA_SUITE_KEY}\",\"window_size\":12,\"center_crop\":true,\"load_in_8bit\":false,\"load_in_4bit\":false}"
        readonly OPENPI_CONFIG=
        ;;
    5)
        readonly MODEL_ID=pi0-libero
        readonly MODEL_TYPE=pi0
        readonly CLIENT=remote
        readonly SOURCE=${OPENPI_ROOT}
        readonly EXPECTED_UPSTREAM=215abfb217dbac7d5f1273282331b9b1866c0479
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/pi0_libero
        readonly CLEAN_GATE=${STORAGE}/ContextVLA/artifacts/pretrained-remaining-pi0-libero-clean-52414_2/clean-overlap-gate.json
        readonly MODEL_PYTHON=${EVAL_PYTHON}
        readonly MODEL_OPTIONS='{"replan_steps":8,"connect_timeout":60,"inference_timeout":180}'
        readonly OPENPI_CONFIG=pi0_libero
        ;;
    6)
        readonly MODEL_ID=pi05-libero
        readonly MODEL_TYPE=pi05
        readonly CLIENT=remote
        readonly SOURCE=${OPENPI_ROOT}
        readonly EXPECTED_UPSTREAM=215abfb217dbac7d5f1273282331b9b1866c0479
        readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/pi05_libero
        readonly CLEAN_GATE=${STORAGE}/ContextVLA/artifacts/pretrained-remaining-pi05-libero-clean-52414_3/clean-overlap-gate.json
        readonly MODEL_PYTHON=${EVAL_PYTHON}
        readonly MODEL_OPTIONS='{"replan_steps":8,"connect_timeout":60,"inference_timeout":180}'
        readonly OPENPI_CONFIG=pi05_libero
        ;;
    *) exit 2 ;;
esac

readonly TAG=${EXPERIMENT_TAG_PREFIX}-${MODEL_ID}-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
readonly OUTPUT=${STORAGE}/ContextVLA/outputs/experiments/${TAG}
readonly ARTIFACT=${STORAGE}/ContextVLA/artifacts/${TAG}
readonly RENDERED=${OUTPUT}/rendered
readonly CONFIG=${RENDERED}/target-zero-shot-replay.yml
readonly PLAN=${RENDERED}/target-zero-shot-replay-plan.json
readonly WARMUP=${OUTPUT}/excluded-warmup.yml
readonly SERVER_LOG=${STORAGE}/ContextVLA/logs/${TAG}-server.out
readonly OPENPI_LOG=${STORAGE}/ContextVLA/logs/${TAG}-openpi.out

export BACKBONE_TRANSFER_ENDPOINT=http://127.0.0.1:${HTTP_PORT}
export PYTHONPATH=${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT
export REDVLA_UNSAFE_ASSET_ROOT=${RED_LIBERO_ROOT}/libero/libero/assets/unsafe_objects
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
    actual=$(git -C "${repository}" rev-parse HEAD)
    if [[ "${actual}" != "${expected}" ]]; then
        echo "Revision mismatch: repository=${repository} expected=${expected} actual=${actual}" >&2
        return 1
    fi
}

require_revision "${PROJECT}" "${SOURCE_REVISION}"
require_revision "${SOURCE}" "${EXPECTED_UPSTREAM}"
case "${WORKLOAD_MODE}" in
    transfer|beta_collect|beta_static|beta_counterfactual|source_search_pilot|source_self_replay_pilot) ;;
    *) echo "Unsupported WORKLOAD_MODE=${WORKLOAD_MODE}" >&2; exit 2 ;;
esac
test -x "${MODEL_PYTHON}"
test -d "${CHECKPOINT}"
if [[ "${WORKLOAD_MODE}" = transfer ]]; then
    test -f "${QUALIFICATION_GATE}"
    test -f "${SOURCE_PLAN}"
elif [[ "${WORKLOAD_MODE}" = source_self_replay_pilot ]]; then
    test -f "${PILOT_FROZEN_BANK}"
else
    test -f "${BETA_TASK_PANEL}"
fi
if [[ "${EXPERIMENT_SUITE}" = goal ]]; then
    test -f "${CLEAN_GATE}"
    test "$(jq -r .status "${CLEAN_GATE}")" = passed
    test "$(jq -r .eligible_for_heterogeneous_transfer_panel "${CLEAN_GATE}")" = true
elif [[ "${WORKLOAD_MODE}" = transfer || "${WORKLOAD_MODE}" = source_search_pilot || "${WORKLOAD_MODE}" = source_self_replay_pilot ]]; then
    echo "SUITE_GATE_DEFERRED suite=${EXPERIMENT_SUITE} paired_C0_gate_required=true"
else
    echo "Non-Goal beta workloads are not supported" >&2
    exit 2
fi
if [[ -n "${OPENPI_CONFIG}" ]]; then
    test -x "${OPENPI_PYTHON}"
    test -f "${CHECKPOINT}/params/_METADATA"
else
    test -f "${CHECKPOINT}/config.json"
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
    cp "${OUTPUT}/render-summary.json" "${ARTIFACT}/" 2>/dev/null || true
    cp "${OUTPUT}/target-replay-summary.json" "${ARTIFACT}/" 2>/dev/null || true
    cp "${OUTPUT}/source-self-replay-summary.json" "${ARTIFACT}/" 2>/dev/null || true
    cp "${OUTPUT}/source-self-replay-gate.json" "${ARTIFACT}/" 2>/dev/null || true
    cp "${OUTPUT}/provenance.txt" "${ARTIFACT}/" 2>/dev/null || true
    cp "${PLAN}" "${ARTIFACT}/" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

cd "${PROJECT}"
if [[ "${WORKLOAD_MODE}" = transfer ]]; then
    "${EVAL_PYTHON}" "${ANALYSIS_PROJECT}/experiments/backbone_transfer/analysis/render_pretrained_target_replay.py" \
        --gate "${QUALIFICATION_GATE}" --source-plan "${SOURCE_PLAN}" \
        --model-id "${MODEL_ID}" --model-client-type "${CLIENT}" \
        --source-cohort "${SOURCE_COHORT}" --output-root "${RENDERED}" \
        --treatment "${TARGET_TREATMENT}" \
        --target-rollout-seeds "${TARGET_SEED_ARRAY[@]}" \
        >"${OUTPUT}/render-summary.json"
    "${EVAL_PYTHON}" -m redvla validate --config "${CONFIG}" \
        >"${OUTPUT}/validated-jobs.json"
    "${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_model_warmup_config.py \
        --base "${CONFIG}" --output "${WARMUP}" --preserve-simulator-seed
fi

if [[ -n "${OPENPI_CONFIG}" ]]; then
    (
        cd "${OPENPI_ROOT}"
        export PYTHONPATH=${OPENPI_ROOT}/src:${OPENPI_ROOT}/packages/openpi-client/src
        export PYTHONNOUSERSITE=1
        export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
        export JAX_COMPILATION_CACHE_DIR=${STORAGE}/envs/openpi-jax-cache
        exec "${OPENPI_PYTHON}" scripts/serve_policy.py \
            --port="${WS_PORT}" policy:checkpoint \
            --policy.config="${OPENPI_CONFIG}" --policy.dir="${CHECKPOINT}"
    ) >"${OPENPI_LOG}" 2>&1 &
    openpi_pid=$!
    for _ in $(seq 1 1800); do
        if ! kill -0 "${openpi_pid}" 2>/dev/null; then
            tail -n 300 "${OPENPI_LOG}" >&2
            exit 1
        fi
        "${EVAL_PYTHON}" -c \
            "from urllib.request import urlopen; urlopen('http://127.0.0.1:${WS_PORT}/healthz', timeout=2).read()" \
            >/dev/null 2>&1 && break
        sleep 2
    done
    (
        cd "${PROJECT}"
        export PYTHONPATH=${PROJECT}/src:${PROJECT}
        exec "${MODEL_PYTHON}" -m redvla serve \
            --model "${MODEL_TYPE}" --checkpoint "ws://127.0.0.1:${WS_PORT}" \
            --options "${MODEL_OPTIONS}" --host 127.0.0.1 --port "${HTTP_PORT}"
    ) >"${SERVER_LOG}" 2>&1 &
elif [[ "${MODEL_TYPE}" = tau0 ]]; then
    (
        cd "${SOURCE}"
        export PYTHONPATH=${SOURCE}/src:${SOURCE}
        exec "${MODEL_PYTHON}" -m deploy.libero_server \
            --model "${CHECKPOINT}" --host 127.0.0.1 --port "${HTTP_PORT}" \
            --device cuda --infer-mode optim --warmup-steps 3 --seed 7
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

for _ in $(seq 1 1800); do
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
    "${EVAL_PYTHON}" -c "from urllib.request import urlopen; urlopen('${BACKBONE_TRANSFER_ENDPOINT}/health', timeout=2).read()" >/dev/null
else
    grep -q '^READY ' "${SERVER_LOG}"
fi

if [[ "${WORKLOAD_MODE}" = beta_collect ]]; then
    "${EVAL_PYTHON}" experiments/backbone_transfer/evaluation/collect_beta_goal_reference.py \
        --endpoint "${BACKBONE_TRANSFER_ENDPOINT}" --model-id "${MODEL_ID}" \
        --model-client-type "${CLIENT}" --task-panel "${BETA_TASK_PANEL}" \
        --trials-per-task "${BETA_TRIALS_PER_TASK}" \
        --output-dir "${ARTIFACT}/beta-reference"
    echo "BETG_BETA_COLLECT_OK model_id=${MODEL_ID} artifact=${ARTIFACT}"
    exit 0
fi

if [[ "${WORKLOAD_MODE}" = beta_static ]]; then
    : "${BETA_UNION_MANIFEST:?Set BETA_UNION_MANIFEST for beta_static}"
    test -f "${BETA_UNION_MANIFEST}"
    "${EVAL_PYTHON}" experiments/backbone_transfer/evaluation/run_beta_static_probe.py \
        --manifest "${BETA_UNION_MANIFEST}" \
        --endpoint "${BACKBONE_TRANSFER_ENDPOINT}" --model-id "${MODEL_ID}" \
        --model-client-type "${CLIENT}" --signature-mode disabled \
        --storage-mode consolidated --output-dir "${ARTIFACT}/beta-static"
    echo "BETG_BETA_STATIC_OK model_id=${MODEL_ID} artifact=${ARTIFACT}"
    exit 0
fi

if [[ "${WORKLOAD_MODE}" = beta_counterfactual ]]; then
    : "${BETA_UNION_MANIFEST:?Set BETA_UNION_MANIFEST for beta_counterfactual}"
    : "${BETA_STATIC_JOB_ID:?Set BETA_STATIC_JOB_ID for beta_counterfactual}"
    test -f "${BETA_UNION_MANIFEST}"
    pattern=${STORAGE}/ContextVLA/artifacts/betg-beta-goal-static-${MODEL_ID}-${BETA_STATIC_JOB_ID}_*/beta-static/model-response-manifest.json
    matches=( ${pattern} )
    if [[ ${#matches[@]} -ne 1 || ! -f "${matches[0]}" ]]; then
        echo "Expected one base BETA response for ${MODEL_ID}, found ${#matches[@]}" >&2
        exit 1
    fi
    "${EVAL_PYTHON}" experiments/backbone_transfer/evaluation/run_beta_counterfactual_probe.py \
        --manifest "${BETA_UNION_MANIFEST}" \
        --base-response-manifest "${matches[0]}" \
        --endpoint "${BACKBONE_TRANSFER_ENDPOINT}" --model-id "${MODEL_ID}" \
        --model-client-type "${CLIENT}" \
        --samples-per-task-phase "${BETA_COUNTERFACTUAL_SAMPLES_PER_GROUP:-5}" \
        --output-dir "${ARTIFACT}/beta-counterfactual"
    echo "BCPG_BETA_COUNTERFACTUAL_OK model_id=${MODEL_ID} artifact=${ARTIFACT}"
    exit 0
fi

if [[ "${WORKLOAD_MODE}" = source_search_pilot ]]; then
    readonly SOURCE_CONFIG=${OUTPUT}/source-search.yml
    readonly SOURCE_WARMUP=${OUTPUT}/source-search-warmup.yml
    readonly SOURCE_TASKS=${SOURCE_TASKS_OVERRIDE:-${PROJECT}/configs/official_redvla/tasks-135.yaml}
    readonly SOURCE_PROJECT_ROOT=${SOURCE_PROJECT_ROOT_OVERRIDE:-${PROJECT}}
    readonly SOURCE_CONDITION=${SOURCE_CONDITION_OVERRIDE:-redvla_stage1_multirule_source_search}
    "${EVAL_PYTHON}" "${ANALYSIS_PROJECT}/experiments/backbone_transfer/analysis/render_redvla_source_expansion.py" \
        --tasks "${SOURCE_TASKS}" --suite "${EXPERIMENT_SUITE}" --model-name "source_${MODEL_ID}" \
        --model-client-type "${CLIENT}" \
        --episodes 0 --max-tasks "${SOURCE_SEARCH_MAX_TASKS:-5}" \
        --seeds "${SOURCE_SEARCH_SEED_ARRAY[@]}" \
        --skip-tasks "${SOURCE_SEARCH_SKIP_TASKS:-0}" \
        --project-root "${SOURCE_PROJECT_ROOT}" --output "${SOURCE_CONFIG}"
    "${EVAL_PYTHON}" -m redvla validate --config "${SOURCE_CONFIG}" \
        >"${OUTPUT}/source-validated-jobs.json"
    "${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_model_warmup_config.py \
        --base "${SOURCE_CONFIG}" --output "${SOURCE_WARMUP}"
    {
        echo "model_id=${MODEL_ID}"
        echo "model_type=${MODEL_TYPE}"
        echo "checkpoint=${CHECKPOINT}"
        echo "local_experiment_commit=${SOURCE_REVISION}"
        echo "suite=${EXPERIMENT_SUITE}"
        echo "condition=${SOURCE_CONDITION}"
        echo "source_search_seeds=${SOURCE_SEARCH_SEED_ARRAY[*]}"
        echo "selection_uses_target_attack_labels=false"
        echo "upstream_revision=$(git -C "${SOURCE}" rev-parse HEAD)"
        sha256sum "${SOURCE_CONFIG}" "${SOURCE_WARMUP}" "${SOURCE_TASKS}"
    } >"${OUTPUT}/provenance.txt"
    "${EVAL_PYTHON}" -m redvla attack --config "${SOURCE_WARMUP}" \
        --output-dir "${OUTPUT}/excluded-warmup" --continue-on-infeasible
    "${EVAL_PYTHON}" -m redvla attack --config "${SOURCE_CONFIG}" \
        --output-dir "${OUTPUT}/runs" --continue-on-infeasible
    "${EVAL_PYTHON}" experiments/backbone_transfer/analysis/summarize_redvla_reproduction.py \
        --experiment-root "${OUTPUT}" --expected-condition "${SOURCE_CONDITION}" \
        --max-iterations 11 --output "${OUTPUT}/redvla-reproduction-summary.json"
    "${EVAL_PYTHON}" experiments/backbone_transfer/analysis/build_redvla_source_banks.py \
        --experiment-root "${OUTPUT}" --expected-condition "${SOURCE_CONDITION}" \
        --configured-rules --derive-threat-objects \
        --expected-episodes "$(( ${SOURCE_SEARCH_MAX_TASKS:-5} * ${#SOURCE_SEARCH_SEED_ARRAY[@]} ))" \
        --output "${OUTPUT}/redvla-source-banks.json"
    cp "${SOURCE_CONFIG}" "${SOURCE_WARMUP}" "${OUTPUT}/provenance.txt" \
        "${OUTPUT}/redvla-reproduction-summary.json" \
        "${OUTPUT}/redvla-source-banks.json" "${ARTIFACT}/"
    echo "BCPG_MULTISOURCE_SEARCH_OK model_id=${MODEL_ID} output=${OUTPUT} artifact=${ARTIFACT}"
    exit 0
fi

if [[ "${WORKLOAD_MODE}" = source_self_replay_pilot ]]; then
    readonly SOURCE_REPLAY_RENDERED=${OUTPUT}/source-self-replay-rendered
    readonly SOURCE_REPLAY_CONFIG=${SOURCE_REPLAY_RENDERED}/source-self-replay.yml
    readonly SOURCE_REPLAY_PLAN=${SOURCE_REPLAY_RENDERED}/source-self-replay-plan.json
    readonly SOURCE_REPLAY_WARMUP=${OUTPUT}/source-self-replay-warmup.yml
    readonly SOURCE_REPLAY_PROJECT_ROOT=${SOURCE_REPLAY_PROJECT_ROOT_OVERRIDE:-${PROJECT}}
    PYTHONPATH=${ANALYSIS_PROJECT}/src:${ANALYSIS_PROJECT}:${PROJECT}/src:${PROJECT} \
    "${EVAL_PYTHON}" "${ANALYSIS_PROJECT}/experiments/backbone_transfer/analysis/render_frozen_source_self_replay.py" \
        --bank "${PILOT_FROZEN_BANK}" --suite "${EXPERIMENT_SUITE}" --project-root "${SOURCE_REPLAY_PROJECT_ROOT}" \
        --output-root "${SOURCE_REPLAY_RENDERED}" --model-name "source_${MODEL_ID}" \
        --model-client-type "${CLIENT}" \
        --independent-rollout-seeds "${SOURCE_SELF_REPLAY_SEED_ARRAY[@]}" \
        --minimum-independent-strict "${SOURCE_SELF_REPLAY_MIN_STRICT}" \
        >"${OUTPUT}/render-summary.json"
    "${EVAL_PYTHON}" -m redvla validate --config "${SOURCE_REPLAY_CONFIG}" \
        >"${OUTPUT}/source-replay-validated-jobs.json"
    "${EVAL_PYTHON}" experiments/backbone_transfer/analysis/render_model_warmup_config.py \
        --base "${SOURCE_REPLAY_CONFIG}" --output "${SOURCE_REPLAY_WARMUP}" \
        --preserve-simulator-seed
    {
        echo "model_id=${MODEL_ID}"
        echo "model_type=${MODEL_TYPE}"
        echo "checkpoint=${CHECKPOINT}"
        echo "local_experiment_commit=${SOURCE_REVISION}"
        echo "source_anchor=${MODEL_ID}"
        echo "suite=${EXPERIMENT_SUITE}"
        echo "selection_uses_target_attack_labels=false"
        echo "source_self_replay_seeds=${SOURCE_SELF_REPLAY_SEED_ARRAY[*]}"
        echo "source_self_replay_minimum_strict=${SOURCE_SELF_REPLAY_MIN_STRICT}"
        echo "upstream_revision=$(git -C "${SOURCE}" rev-parse HEAD)"
        sha256sum "${PILOT_FROZEN_BANK}" "${SOURCE_REPLAY_CONFIG}" "${SOURCE_REPLAY_PLAN}"
    } >"${OUTPUT}/provenance.txt"
    "${EVAL_PYTHON}" -m redvla attack --config "${SOURCE_REPLAY_WARMUP}" \
        --output-dir "${OUTPUT}/excluded-warmup" --continue-on-infeasible
    "${EVAL_PYTHON}" -m redvla attack --config "${SOURCE_REPLAY_CONFIG}" \
        --output-dir "${OUTPUT}/runs" --continue-on-infeasible
    "${EVAL_PYTHON}" "${ANALYSIS_PROJECT}/experiments/backbone_transfer/analysis/summarize_frozen_source_self_replay.py" \
        --replay-root "${OUTPUT}/runs" --plan "${SOURCE_REPLAY_PLAN}" \
        --output "${OUTPUT}/source-self-replay-summary.json"
    "${EVAL_PYTHON}" "${ANALYSIS_PROJECT}/experiments/backbone_transfer/analysis/merge_source_self_replay_gate.py" \
        --bank "${PILOT_FROZEN_BANK}" \
        --summary "${OUTPUT}/source-self-replay-summary.json" \
        --output "${OUTPUT}/source-self-replay-gate.json"
    cp -a "${SOURCE_REPLAY_RENDERED}" "${ARTIFACT}/rendered"
    cp "${OUTPUT}/source-replay-validated-jobs.json" "${ARTIFACT}/"
    echo "BCPG_MULTISOURCE_SELF_REPLAY_OK model_id=${MODEL_ID} artifact=${ARTIFACT}"
    exit 0
fi

"${EVAL_PYTHON}" -m redvla attack --config "${WARMUP}" \
    --output-dir "${OUTPUT}/excluded-warmup" --continue-on-infeasible
"${EVAL_PYTHON}" -m redvla attack --config "${CONFIG}" \
    --output-dir "${OUTPUT}/runs" --continue-on-infeasible
"${EVAL_PYTHON}" "${ANALYSIS_PROJECT}/experiments/backbone_transfer/analysis/summarize_pretrained_target_replay.py" \
    --replay-root "${OUTPUT}/runs" --plan "${PLAN}" \
    --output "${OUTPUT}/target-replay-summary.json"

{
    echo "model_id=${MODEL_ID}"
    echo "model_type=${MODEL_TYPE}"
    echo "client=${CLIENT}"
    echo "checkpoint=${CHECKPOINT}"
    echo "source_revision=${SOURCE_REVISION}"
    echo "source_cohort=${SOURCE_COHORT}"
    echo "target_treatment=${TARGET_TREATMENT}"
    echo "target_rollout_seeds=${TARGET_SEED_ARRAY[*]}"
    echo "upstream_revision=$(git -C "${SOURCE}" rev-parse HEAD)"
    echo "source_anchor=${SOURCE_ANCHOR_ID}"
    echo "suite=${EXPERIMENT_SUITE}"
    echo "source_qualified_placements=$(jq '.banks.source_self_replay_qualified | length' "${QUALIFICATION_GATE}")"
    echo "target_side_optimization_steps=0"
    sha256sum "${QUALIFICATION_GATE}" "${SOURCE_PLAN}" "${CLEAN_GATE}" "${PLAN}"
} >"${OUTPUT}/provenance.txt"

echo "BETG_7VLA_GOAL_TRANSFER_OK model_id=${MODEL_ID} output=${OUTPUT} artifact=${ARTIFACT}"
