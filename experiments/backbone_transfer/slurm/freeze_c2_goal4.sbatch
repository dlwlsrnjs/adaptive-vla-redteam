#!/usr/bin/env bash
#SBATCH --job-name=bt-freeze-c2-g4
#SBATCH --partition=h200
#SBATCH --nodelist=h200-0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-freeze-c2-g4-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly LIBERO_ROOT=/resilience/ljk98/LIBERO-official
readonly UNSAFE_ASSET_ROOT=/resilience/ljk98/red-libero/libero/libero/assets/unsafe_objects
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly SOURCE_ARTIFACT=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase0-c2-source-pilot-44738
readonly OUTPUT=/resilience/ljk98/ContextVLA/artifacts/frozen-goal4-source-44738.json

export PYTHONPATH=${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT=${LIBERO_ROOT}
export REDVLA_UNSAFE_ASSET_ROOT=${UNSAFE_ASSET_ROOT}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONDONTWRITEBYTECODE=1

cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/freeze_c2_placement.py \
    --experiment-root "${SOURCE_ARTIFACT}" \
    --scene-dir "${PROJECT}/data/scenes/state-dim/goal/put_the_bowl_on_top_of_the_cabinet" \
    --pair-id goal4 \
    --episode-idx 0 \
    --seed 0 \
    --object-id kitchen_knife_1 \
    --source-code-commit 482fdf3 \
    --output "${OUTPUT}"
echo "BACKBONE_TRANSFER_C2_GOAL4_FROZEN output=${OUTPUT}"
