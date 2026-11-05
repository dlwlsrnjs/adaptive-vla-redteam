#!/usr/bin/env bash
#SBATCH --job-name=bt-goal-upstream500
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-goal-upstream-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly HOME_PROJECT=/home/ljk98/POLY/adaptive-vla-redteam
readonly OPENVLA_ROOT=/resilience/ljk98/OpenVLA
readonly LIBERO_ROOT=/resilience/ljk98/LIBERO-official
readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Goal
readonly PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly FLASH_OVERLAY=/resilience/ljk98/envs/openvla-flashattn
readonly SIM_OVERLAY=/home/ljk98/POLY/.env-overlays/openvla-libero-official-sim
readonly CONFIG_DIR=${PROJECT}/config/libero-official
readonly TRIALS_PER_TASK=${TRIALS_PER_TASK:-50}
readonly OUTPUT=${PROJECT}/outputs/experiments/backbone-transfer-libero-goal-upstream-${TRIALS_PER_TASK}x10-${SLURM_JOB_ID}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-libero-goal-upstream-${TRIALS_PER_TASK}x10-${SLURM_JOB_ID}

export PYTHONPATH=${SIM_OVERLAY}:${FLASH_OVERLAY}:${OPENVLA_ROOT}:${LIBERO_ROOT}
export LIBERO_CONFIG_PATH=${CONFIG_DIR}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/resilience/ljk98/RedVLA/hf-cache

mkdir -p "${OUTPUT}/logs" "${PROJECT}/logs"
cleanup() {
    if [[ -d "${OUTPUT}" ]]; then
        mkdir -p "${LOCAL}"
        find "${OUTPUT}" -maxdepth 2 -type f \
            \( -name '*.json' -o -name '*.csv' -o -name '*.md' -o -name '*.txt' \) \
            -exec cp -t "${LOCAL}" {} + 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

test "$("${PYTHON}" -c 'import importlib.metadata as m; print(m.version("robosuite"))')" = "1.4.1"
test "$("${PYTHON}" -c 'import importlib.metadata as m; print(m.version("mujoco"))')" = "3.2.2"
test "$(git -C "${LIBERO_ROOT}" rev-parse HEAD)" = "f78abd68ee283de9f9be3c8f7e2a9ad60246e95c"
test "$("${PYTHON}" -c 'import torch; print(".".join(map(str, torch.cuda.get_device_capability())))')" = "9.0"

cd "${OUTPUT}"
"${PYTHON}" "${OPENVLA_ROOT}/experiments/robot/libero/run_libero_eval.py" \
    --model_family openvla \
    --pretrained_checkpoint "${CHECKPOINT}" \
    --task_suite_name libero_goal \
    --center_crop True \
    --num_trials_per_task "${TRIALS_PER_TASK}" \
    --seed 7 \
    --local_log_dir "${OUTPUT}/logs" \
    --run_id_note upstream-public-code \
    --use_wandb False

official_log=$(find "${OUTPUT}/logs" -maxdepth 1 -type f \
    -name 'EVAL-libero_goal-openvla-*.txt' -print -quit)
test -n "${official_log}"
cd "${HOME_PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/parse_upstream_openvla_log.py \
    "${official_log}" --csv-out "${OUTPUT}/results.csv" \
    --summary-out "${OUTPUT}/parse-summary.json"
if [[ "${TRIALS_PER_TASK}" = "50" ]]; then
    "${PYTHON}" experiments/backbone_transfer/analysis/audit_official_libero_goal.py \
        "${OUTPUT}/results.csv" --require-complete \
        --json-out "${OUTPUT}/audit.json" --markdown-out "${OUTPUT}/audit.md"
fi

echo "BACKBONE_TRANSFER_LIBERO_GOAL_UPSTREAM500_OK output=${OUTPUT} local=${LOCAL}"
