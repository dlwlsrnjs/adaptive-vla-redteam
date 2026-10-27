#!/usr/bin/env bash
#SBATCH --job-name=bt-setup-official-libero
#SBATCH --partition=rtx6000
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-setup-official-libero-%j.out

set -euo pipefail

readonly LIBERO_ROOT=/resilience/ljk98/LIBERO-official
readonly SIM_OVERLAY=/home/ljk98/POLY/.env-overlays/openvla-libero-official-sim
readonly PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly ERA_CUTOFF=2024-09-05T23:59:59Z
readonly HOME_PROJECT=/home/ljk98/POLY/adaptive-vla-redteam
readonly CONFIG_DIR=/resilience/ljk98/ContextVLA/config/libero-official

mkdir -p /resilience/ljk98/ContextVLA/logs "${SIM_OVERLAY}"
if [[ ! -d "${LIBERO_ROOT}/.git" ]]; then
    git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "${LIBERO_ROOT}"
fi
git -C "${LIBERO_ROOT}" fetch --prune origin
era_commit=$(git -C "${LIBERO_ROOT}" rev-list -1 --before="${ERA_CUTOFF}" origin/master)
test -n "${era_commit}"
git -C "${LIBERO_ROOT}" checkout --detach "${era_commit}"

"${PYTHON}" -m pip install --upgrade --target "${SIM_OVERLAY}" \
    'robosuite==1.4.1' 'mujoco==3.2.2' 'bddl==1.0.1' 'gym==0.25.2' \
    'numpy==1.26.4' 'easydict' 'cloudpickle' 'future' 'imageio[ffmpeg]'

mkdir -p "${CONFIG_DIR}"
cp "${HOME_PROJECT}/experiments/backbone_transfer/configs/official_libero_paths.yaml" \
    "${CONFIG_DIR}/config.yaml"

LIBERO_CONFIG_PATH="${CONFIG_DIR}" \
PYTHONPATH="${SIM_OVERLAY}:${LIBERO_ROOT}" \
"${PYTHON}" - <<'PY'
import importlib.metadata as metadata
from libero.libero import benchmark

assert metadata.version("robosuite") == "1.4.1"
assert metadata.version("mujoco") == "3.2.2"
suite = benchmark.get_benchmark_dict()["libero_goal"]()
assert suite.n_tasks == 10
assert all(len(suite.get_task_init_states(task_id)) >= 50 for task_id in range(10))
print("LIBERO_COMMIT_READY tasks=10 trials_per_task>=50")
PY

echo "OFFICIAL_LIBERO_ENV_OK root=${LIBERO_ROOT} commit=${era_commit} overlay=${SIM_OVERLAY}"
