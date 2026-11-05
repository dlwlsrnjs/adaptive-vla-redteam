#!/usr/bin/env bash
#SBATCH --job-name=bt-goal1-prime
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/resilience/ljk98/ContextVLA/artifacts/goal1-fixture-priming-%j.log

set -euo pipefail

readonly HOME_PROJECT=/home/ljk98/POLY/adaptive-vla-redteam
readonly EVAL_PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly SCENE=${HOME_PROJECT}/data/scenes/clean/goal/open_the_top_drawer_and_put_the_bowl_inside

export PYTHONPATH=${HOME_PROJECT}/src:${HOME_PROJECT}
export RED_LIBERO_ROOT=/resilience/ljk98/red-libero
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONDONTWRITEBYTECODE=1

cd "${HOME_PROJECT}"
for mode in none suite env_construct env_reset; do
    "${EVAL_PYTHON}" experiments/backbone_transfer/evaluation/probe_goal1_fixture_priming.py \
        --mode "${mode}" --scene-dir "${SCENE}"
done
