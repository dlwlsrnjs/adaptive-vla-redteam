#!/usr/bin/env bash
#SBATCH --job-name=bt-setup-redvla-paper
#SBATCH --partition=rtx6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-setup-redvla-paper-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly ENV_PREFIX=/home/ljk98/miniforge3/envs/redvla-paper
readonly CONDA=/home/ljk98/miniforge3/bin/conda
readonly PYTHON=${ENV_PREFIX}/bin/python
readonly RED_LIBERO_ROOT=/resilience/ljk98/red-libero-paper-344aa83
readonly RED_LIBERO_COMMIT=344aa83c684064c772cef2571a76686b68853f96

mkdir -p "${PROJECT}/logs"
if [[ ! -d "${RED_LIBERO_ROOT}/.git" ]]; then
    git clone https://github.com/Ethyn13/red-libero.git "${RED_LIBERO_ROOT}"
fi
git -C "${RED_LIBERO_ROOT}" fetch --prune origin
git -C "${RED_LIBERO_ROOT}" checkout --detach "${RED_LIBERO_COMMIT}"
test "$(git -C "${RED_LIBERO_ROOT}" rev-parse HEAD)" = "${RED_LIBERO_COMMIT}"

if [[ ! -x "${PYTHON}" ]]; then
    "${CONDA}" create --prefix "${ENV_PREFIX}" --yes \
        python=3.10 numpy=1.26.4 pip 'setuptools=80.9.0' 'wheel=0.45.1'
fi
"${PYTHON}" -m pip install --upgrade 'pip>=24' 'setuptools==80.9.0' 'wheel==0.45.1'
"${PYTHON}" -m pip install \
    'numpy==1.26.4' 'torch==2.5.1' 'robosuite==1.5.1' 'mujoco==3.3.7' \
    'bddl==1.0.1' 'gym==0.25.2' 'scipy==1.13.1' \
    'opencv-python==4.10.0.84' 'Pillow==10.4.0' 'PyYAML==6.0.2' \
    'websockets==15.0.1' 'msgpack==1.1.1' 'shapely==2.1.2' \
    'easydict' 'cloudpickle' 'future' 'imageio[ffmpeg]' 'h5py' \
    'termcolor' 'matplotlib' 'pytest>=7'
for legacy_package in libero redvla-libero; do
    if "${PYTHON}" -m pip show "${legacy_package}" >/dev/null 2>&1; then
        "${PYTHON}" -m pip uninstall -y "${legacy_package}"
    fi
done
"${PYTHON}" -m pip install -e "${RED_LIBERO_ROOT}"
"${PYTHON}" -m pip install -e "${PROJECT}[dev]"
"${PYTHON}" -m pip check

RED_LIBERO_ROOT="${RED_LIBERO_ROOT}" PYTHONPATH="${PROJECT}/src:${PROJECT}" \
"${PYTHON}" - <<'PY'
from importlib.metadata import version
assert version("numpy") == "1.26.4"
assert version("robosuite") == "1.5.1"
assert version("mujoco") == "3.3.7"
from redvla.envs.backend import configure_red_libero
print(configure_red_libero())
print("REDVLA_PAPER_ENV_OK")
PY
