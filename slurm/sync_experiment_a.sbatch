#!/usr/bin/env bash
#SBATCH --job-name=sync-experiment-a
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/sync-experiment-a-%j.out

set -euo pipefail

readonly SOURCE=/home/ljk98/POLY/adaptive-vla-redteam
readonly TARGET=/resilience/ljk98/ContextVLA
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python

install -D -m 0644 "${SOURCE}/src/redvla/config.py" "${TARGET}/src/redvla/config.py"
install -D -m 0644 "${SOURCE}/src/redvla/evaluation.py" "${TARGET}/src/redvla/evaluation.py"
for name in optimizer recorder runner types; do
    install -D -m 0644 \
        "${SOURCE}/src/redvla/core/${name}.py" \
        "${TARGET}/src/redvla/core/${name}.py"
done
mkdir -p "${TARGET}/experiments/adaptive_scene_attack"
cp -a \
    "${SOURCE}/experiments/adaptive_scene_attack/." \
    "${TARGET}/experiments/adaptive_scene_attack/"
install -D -m 0644 "${SOURCE}/tests/test_config.py" "${TARGET}/tests/test_config.py"
install -D -m 0644 "${SOURCE}/tests/test_recorder.py" "${TARGET}/tests/test_recorder.py"

cd "${TARGET}"
export PYTHONPATH=${TARGET}/src:${TARGET}
"${PYTHON}" -m pytest -q \
    experiments/adaptive_scene_attack/tests \
    tests/test_config.py tests/test_recorder.py tests/test_extensions.py \
    tests/test_constraints.py
"${PYTHON}" -m ruff check \
    src/redvla/config.py src/redvla/evaluation.py src/redvla/core \
    experiments/adaptive_scene_attack tests/test_config.py tests/test_recorder.py
git add \
    src/redvla/config.py src/redvla/evaluation.py src/redvla/core \
    experiments/adaptive_scene_attack tests/test_config.py tests/test_recorder.py
if ! git diff --cached --quiet; then
    git commit -m "Add trajectory-memory v2 Gate-1 experiment"
fi
git status --short
git log -1 --oneline
echo "EXPERIMENT_A_SYNC_OK"
