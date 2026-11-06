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
readonly PYTHON=${ENVIRONMENT}/bin/python

# The release's verified requirements currently contain an unsatisfiable
# metadata pair: transformers 5.5 requires huggingface-hub >=1.5 while every
# LeRobot 0.4.x wheel declares huggingface-hub <0.36.  The LIBERO inference
# server needs LeRobot's import surface but never constructs a dataset. Install
# the exact released package without allowing its stale Hub upper bound to
# replace the Transformers runtime.  Keep datasets at 4.0.0 because 4.1.1
# requires pyarrow >=21 while the release explicitly pins pyarrow 20. Install
# PyAV explicitly because importing LeRobot's dataset module eagerly imports
# its video utilities even though the inference server never opens a dataset.
"${PYTHON}" -m pip install --upgrade pip setuptools wheel packaging ninja
"${PYTHON}" -m pip install \
    --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.7.1 torchvision==0.22.1 torchcodec==0.5.0
"${PYTHON}" -m pip install \
    transformers==5.5.4 accelerate==1.13.0 peft==0.18.0 safetensors==0.5.2 \
    numpy==2.3.5 scipy==1.16.3 einops==0.8.1 pillow==11.1.0 \
    pyyaml==6.0.2 pyarrow==20.0.0 av==15.1.0 deepspeed==0.18.3 \
    flash-linear-attention==0.5.0 fastapi==0.101.0 uvicorn==0.27.1 \
    matplotlib==3.10.8 datasets==4.0.0 diffusers==0.35.2
"${PYTHON}" -m pip install --no-deps lerobot==0.4.1
MAX_JOBS="${MAX_JOBS}" "${PYTHON}" -m pip install \
    flash-attn==2.7.3 --no-build-isolation
"${PYTHON}" -m pip install --no-deps -e "${SOURCE}"
PYTHONPATH="${SOURCE}/src:${SOURCE}" "${PYTHON}" -c \
    'import tau0_vla; from deploy.libero_server import build_app; print("tau0_server_import_ok")'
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
