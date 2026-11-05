#!/usr/bin/env bash
#SBATCH --job-name=betg-beta-s-mistral
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/betg-beta-s-mistral-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly OPENVLA_ROOT=/resilience/ljk98/OpenVLA
readonly CHECKPOINT=/resilience/ljk98/ContextVLA/checkpoints/phase1/openvla-dinosiglip-mistral-v01-libero-goal-pilot-5000
readonly MODEL_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly FLASH_OVERLAY=/resilience/ljk98/envs/openvla-flashattn
readonly MANIFEST=/resilience/ljk98/ContextVLA/artifacts/beta-goal-c0-initial-v0/beta-s-manifest.json
readonly LLAMA=/resilience/ljk98/ContextVLA/artifacts/betg-beta-s-llama-51040/model-response-manifest.json
readonly OUTPUT=${PROJECT}/outputs/experiments/betg-beta-s-mistral-${SLURM_JOB_ID}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/betg-beta-s-mistral-${SLURM_JOB_ID}
readonly SERVER_LOG=${PROJECT}/logs/betg-beta-s-mistral-server-${SLURM_JOB_ID}.out

export BETA_STATIC_ENDPOINT=http://127.0.0.1:8016
export PYTHONPATH=${FLASH_OVERLAY}:${PROJECT}/src:${PROJECT}
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/resilience/ljk98/RedVLA/hf-cache

test -f "${CHECKPOINT}/config.json"
test -f "${MANIFEST}"
test -f "${LLAMA}"
mkdir -p "$(dirname "${OUTPUT}")" "${PROJECT}/logs"
server_pid=""
cleanup() {
    if [[ -n "${server_pid}" ]] && kill -0 "${server_pid}" 2>/dev/null; then
        kill "${server_pid}"
        wait "${server_pid}" || true
    fi
}
trap cleanup EXIT INT TERM

cd "${PROJECT}"
"${MODEL_PYTHON}" -m redvla serve \
    --model openvla --source-root "${OPENVLA_ROOT}" --checkpoint "${CHECKPOINT}" \
    --options '{"unnorm_key":"libero_goal","center_crop":true,"official_libero_preprocess":true,"load_in_8bit":false,"load_in_4bit":false,"expected_vision_backbone_id":"dinosiglip-vit-so-224px","expected_llm_backbone_id":"mistral-v0.1-7b-pure","expected_n_action_bins":256}' \
    --host 127.0.0.1 --port 8016 >"${SERVER_LOG}" 2>&1 &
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

"${EVAL_PYTHON}" experiments/backbone_transfer/evaluation/run_beta_static_probe.py \
    --manifest "${MANIFEST}" --endpoint "${BETA_STATIC_ENDPOINT}" \
    --model-id openvla-mistral-v01-7b-libero-goal-pilot-5000 --output-dir "${OUTPUT}"
"${EVAL_PYTHON}" experiments/backbone_transfer/analysis/analyze_beta_static_pair.py \
    --beta-manifest "${MANIFEST}" --left-response "${LLAMA}" \
    --right-response "${OUTPUT}/model-response-manifest.json" \
    --output "${OUTPUT}/llama2-mistral-beta-s-pair.json"
mkdir -p "${LOCAL}"
cp -a "${OUTPUT}/." "${LOCAL}/"
echo "BETG_BETA_STATIC_MISTRAL_OK output=${OUTPUT} local=${LOCAL}"
