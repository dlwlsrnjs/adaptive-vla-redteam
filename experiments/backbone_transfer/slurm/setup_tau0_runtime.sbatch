#!/usr/bin/env bash
#SBATCH --job-name=bt-setup-tau0
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-setup-tau0-%j.out

set -euo pipefail

readonly STORAGE=/resilience/ljk98
readonly SOURCE=${STORAGE}/vla-upstreams/tau-0-vla
readonly ENVIRONMENT=${STORAGE}/envs/tau0-vla
readonly ARTIFACT=${STORAGE}/ContextVLA/artifacts/tau0-runtime-${SLURM_JOB_ID}
readonly EXPECTED_REVISION=d804047f7b2d61c45077daada3183703aeed8cf5
readonly UV=/home/ljk98/.local/bin/uv

mkdir -p "${STORAGE}/ContextVLA/logs" "${STORAGE}/envs" "${STORAGE}/cache/pip" \
    "${STORAGE}/cache/uv" "${STORAGE}/cache/uv-python" "${STORAGE}/tmp" "${ARTIFACT}"
test "$(findmnt -T "${STORAGE}" -n -o TARGET)" = /resilience
test "$(git -C "${SOURCE}" rev-parse HEAD)" = "${EXPECTED_REVISION}"

export PIP_CACHE_DIR=${STORAGE}/cache/pip
export UV_CACHE_DIR=${STORAGE}/cache/uv
export UV_PYTHON_INSTALL_DIR=${STORAGE}/cache/uv-python
export TMPDIR=${STORAGE}/tmp
export HF_HOME=${STORAGE}/RedVLA/hf-cache
export MAX_JOBS=4

if [[ ! -x "${ENVIRONMENT}/bin/python" ]]; then
    "${UV}" python install 3.11
    "${UV}" venv --python 3.11 --seed "${ENVIRONMENT}"
fi

cd "${SOURCE}"
PYTHON_BIN="${ENVIRONMENT}/bin/python" bash scripts/setup.sh
"${ENVIRONMENT}/bin/python" -m pip freeze >"${ARTIFACT}/pip-freeze.txt"
"${ENVIRONMENT}/bin/python" - <<'PY' >"${ARTIFACT}/runtime.txt"
import importlib.metadata as metadata
import torch

for package in ("torch", "torchvision", "torchcodec", "transformers", "flash-attn", "tau0_vla"):
    print(f"{package}=={metadata.version(package)}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"torch_cuda={torch.version.cuda}")
print(f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}")
PY
git -C "${SOURCE}" rev-parse HEAD >"${ARTIFACT}/upstream-revision.txt"
du -sh "${ENVIRONMENT}" >"${ARTIFACT}/size.txt"
echo "TAU0_RUNTIME_READY environment=${ENVIRONMENT} artifact=${ARTIFACT}"
