#!/usr/bin/env bash
#SBATCH --job-name=bcpg-openvla-beta
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bcpg-openvla-beta-%j.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
: "${MERGE_JOB_ID:?Set MERGE_JOB_ID to the BETA union merge job ID}"
readonly STORAGE=/resilience/ljk98
readonly PROJECT=${STORAGE}/ContextVLA-snapshots/${SOURCE_REVISION}
readonly OPENVLA_ROOT=${STORAGE}/OpenVLA
readonly CHECKPOINT=${STORAGE}/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Goal
readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly FLASH_OVERLAY=${STORAGE}/envs/openvla-flashattn
readonly MANIFEST=${STORAGE}/ContextVLA/artifacts/betg-beta-goal-union-${MERGE_JOB_ID}/beta-s-union-manifest.json
readonly ARTIFACT=${STORAGE}/ContextVLA/artifacts/bcpg-openvla-beta-union-static-${SLURM_JOB_ID}
readonly SERVER_LOG=${STORAGE}/ContextVLA/logs/bcpg-openvla-beta-server-${SLURM_JOB_ID}.out
readonly PORT=8514

export BETA_STATIC_ENDPOINT=http://127.0.0.1:${PORT}
export PYTHONPATH=${FLASH_OVERLAY}:${PROJECT}/src:${PROJECT}
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=${STORAGE}/RedVLA/hf-cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

test "$(git -C "${PROJECT}" rev-parse HEAD)" = "${SOURCE_REVISION}"
test -f "${MANIFEST}"
mkdir -p "${STORAGE}/ContextVLA/logs"
server_pid=""
cleanup() {
    if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
        kill "${server_pid}"
        wait "${server_pid}" || true
    fi
    cp "${SERVER_LOG}" "${ARTIFACT}/server.out" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

cd "${PROJECT}"
"${MODEL_PYTHON}" -m redvla serve \
    --model openvla --source-root "${OPENVLA_ROOT}" --checkpoint "${CHECKPOINT}" \
    --options '{"unnorm_key":"libero_goal","center_crop":true,"official_libero_preprocess":true,"load_in_8bit":false,"load_in_4bit":false,"expected_vision_backbone_id":"dinosiglip-vit-so-224px","expected_llm_backbone_id":"llama2-7b-pure","expected_n_action_bins":256}' \
    --host 127.0.0.1 --port "${PORT}" >"${SERVER_LOG}" 2>&1 &
server_pid=$!
for _ in $(seq 1 1800); do
    grep -q '^READY ' "${SERVER_LOG}" && break
    if ! kill -0 "${server_pid}" 2>/dev/null; then
        tail -n 300 "${SERVER_LOG}" >&2
        exit 1
    fi
    sleep 2
done
grep -q '^READY ' "${SERVER_LOG}"

"${EVAL_PYTHON}" experiments/backbone_transfer/evaluation/run_beta_static_probe.py \
    --manifest "${MANIFEST}" --endpoint "${BETA_STATIC_ENDPOINT}" \
    --model-id openvla-llama2-7b-libero-goal --signature-mode disabled \
    --storage-mode consolidated --output-dir "${ARTIFACT}/beta-static"
echo "BCPG_OPENVLA_BETA_UNION_STATIC_OK artifact=${ARTIFACT}"
