#!/usr/bin/env bash
#SBATCH --job-name=bt-c1-physics
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-c1-physics-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly LIBERO_ROOT=/resilience/ljk98/LIBERO-official
readonly UNSAFE_ASSET_ROOT=/resilience/ljk98/red-libero/libero/libero/assets/unsafe_objects
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly OUTPUT=${PROJECT}/outputs/experiments/c1-physics-${SLURM_JOB_ID}.json
readonly LOCAL=/home/ljk98/POLY/contextvla-artifacts/c1-physics-${SLURM_JOB_ID}.json

export PYTHONPATH=${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT=${LIBERO_ROOT}
export REDVLA_UNSAFE_ASSET_ROOT=${UNSAFE_ASSET_ROOT}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONDONTWRITEBYTECODE=1

cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/validate_c1_candidates.py \
    --candidate-manifest experiments/backbone_transfer/configs/c1_candidate_manifest.json \
    --scene-base data/scenes/state-dim/goal \
    --output "${OUTPUT}"
cp "${OUTPUT}" "${LOCAL}"
echo "C1_PHYSICS_OK output=${OUTPUT} local=${LOCAL}"
