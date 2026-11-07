#!/usr/bin/env bash
#SBATCH --job-name=bt-method-env
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --array=0-2%1
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-method-env-%A_%a.out

set -euo pipefail

readonly STORAGE=/resilience/ljk98
readonly PROJECT=/home/ljk98/POLY/adaptive-vla-redteam
readonly OPENVLA_FAMILY_OVERLAY=${STORAGE}/envs/openvla-family-runtime-overlay
readonly ARTIFACT=${STORAGE}/ContextVLA/artifacts/pretrained-method-env-${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_TASK_ID}
mkdir -p "${ARTIFACT}" "${STORAGE}/ContextVLA/logs"

case "${SLURM_ARRAY_TASK_ID}" in
    0)
        readonly MODEL_ID=tau0-vla-libero
        readonly PYTHON=${STORAGE}/envs/tau0-vla/bin/python
        readonly SOURCE=${STORAGE}/vla-upstreams/tau-0-vla
        readonly EXTRA_PYTHONPATH=
        readonly IMPORTS='import torch, transformers, flash_attn, tau0_vla; from deploy.libero_server import build_app'
        ;;
    1)
        readonly MODEL_ID=cronusvla-7b
        readonly PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
        readonly SOURCE=${STORAGE}/vla-upstreams/CronusVLA
        readonly EXTRA_PYTHONPATH=${OPENVLA_FAMILY_OVERLAY}
        readonly IMPORTS='import tensorflow as tf; tf.config.set_visible_devices([], "GPU"); import torch, transformers, flash_attn, tensorflow_io, vla; from experiments.Libero.robot.cronus_utils import CronusServer'
        ;;
    2)
        readonly MODEL_ID=univla-7b
        readonly PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
        readonly SOURCE=${STORAGE}/vla-upstreams/UniVLA
        readonly EXTRA_PYTHONPATH=${OPENVLA_FAMILY_OVERLAY}
        readonly IMPORTS='import tensorflow as tf; tf.config.set_visible_devices([], "GPU"); import torch, transformers, flash_attn, braceexpand; from experiments.robot.robot_utils import get_model, get_latent_action; from prismatic.models.policy.transformer_utils import MAPBlock'
        ;;
    *) exit 2 ;;
esac

test -x "${PYTHON}"
test -d "${SOURCE}"
readonly BASE_PYTHONPATH=${PROJECT}/src:${PROJECT}:${SOURCE}
if [[ -n "${EXTRA_PYTHONPATH}" ]]; then
    readonly RUNTIME_PYTHONPATH=${EXTRA_PYTHONPATH}:${BASE_PYTHONPATH}
else
    readonly RUNTIME_PYTHONPATH=${BASE_PYTHONPATH}
fi
PYTHONPATH="${RUNTIME_PYTHONPATH}" "${PYTHON}" -c "${IMPORTS}"
PYTHONPATH="${RUNTIME_PYTHONPATH}" "${PYTHON}" - <<'PY' >"${ARTIFACT}/runtime.json"
import json
import sys
import torch
import transformers

print(json.dumps({
    "python": sys.version,
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "transformers": transformers.__version__,
}, indent=2))
PY
printf 'model_id=%s\npython=%s\nsource=%s\noverlay=%s\n' \
    "${MODEL_ID}" "${PYTHON}" "${SOURCE}" "${EXTRA_PYTHONPATH}" >"${ARTIFACT}/provenance.txt"
echo "PRETRAINED_METHOD_ENV_OK model_id=${MODEL_ID} artifact=${ARTIFACT}"
