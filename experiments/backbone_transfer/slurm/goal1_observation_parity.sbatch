#!/usr/bin/env bash
#SBATCH --job-name=bt-goal1-obs
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-goal1-obs-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly HOME_PROJECT=/home/ljk98/POLY/adaptive-vla-redteam
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly OUTPUT=${PROJECT}/outputs/experiments/backbone-transfer-goal1-observation-parity-${SLURM_JOB_ID}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-goal1-observation-parity-${SLURM_JOB_ID}

export PYTHONPATH=${HOME_PROJECT}/src:${HOME_PROJECT}
export RED_LIBERO_ROOT=/resilience/ljk98/red-libero
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONDONTWRITEBYTECODE=1

cd "${HOME_PROJECT}"
"${EVAL_PYTHON}" experiments/backbone_transfer/evaluation/diagnose_goal1_observation_parity.py \
    --scene-dir "${HOME_PROJECT}/data/scenes/clean/goal/open_the_top_drawer_and_put_the_bowl_inside" \
    --episode-idx 0 \
    --output-dir "${OUTPUT}"

mkdir -p "${LOCAL}"
cp -a "${OUTPUT}/." "${LOCAL}/"
echo "BACKBONE_TRANSFER_GOAL1_OBSERVATION_PARITY_OK output=${OUTPUT} local=${LOCAL}"
