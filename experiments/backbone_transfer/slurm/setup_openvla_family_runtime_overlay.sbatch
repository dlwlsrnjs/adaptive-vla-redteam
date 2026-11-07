#!/usr/bin/env bash
#SBATCH --job-name=bt-setup-vla-fam
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-setup-vla-fam-%j.out

set -euo pipefail

readonly STORAGE=/resilience/ljk98
readonly PROJECT=/home/ljk98/POLY/adaptive-vla-redteam
readonly BASE_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly OVERLAY=${STORAGE}/envs/openvla-family-runtime-overlay
readonly LLAMA_SOURCE=${STORAGE}/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Goal
readonly LLAMA_LOCAL=${STORAGE}/RedVLA/checkpoints/runtime/Llama-2-7b-hf-local
readonly ARTIFACT=${STORAGE}/ContextVLA/artifacts/openvla-family-runtime-${SLURM_JOB_ID}

mkdir -p "${OVERLAY}" "${ARTIFACT}" "${STORAGE}/ContextVLA/logs" \
    "${STORAGE}/cache/pip" "${STORAGE}/tmp"
test "$(findmnt -T "${STORAGE}" -n -o TARGET)" = /resilience

export PIP_CACHE_DIR=${STORAGE}/cache/pip
export TMPDIR=${STORAGE}/tmp
export MAX_JOBS=4

"${BASE_PYTHON}" -m pip install \
    --target "${OVERLAY}" --no-deps --no-build-isolation \
    flash-attn==2.5.5
"${BASE_PYTHON}" -m pip install \
    --target "${OVERLAY}" --no-deps --upgrade \
    tensorflow-io==0.37.1 braceexpand==0.1.7 \
    opencv-python==4.10.0.84 omegaconf==2.3.0 \
    antlr4-python3-runtime==4.9.3 webdataset==0.2.111

# CronusVLA's released checkpoint contains all language-model weights, but its
# loader still asks the gated Meta repository for the public architecture
# config and tokenizer. Reuse the byte-identical Llama tokenizer shipped with
# the local OpenVLA checkpoint and stage the standard Llama-2 7B config so the
# runtime is offline and does not depend on a personal Hugging Face token.
mkdir -p "${LLAMA_LOCAL}"
install -C -m 0644 \
    "${PROJECT}/experiments/backbone_transfer/assets/llama2_7b_config.json" \
    "${LLAMA_LOCAL}/config.json"
for tokenizer_file in tokenizer.model tokenizer.json tokenizer_config.json \
    special_tokens_map.json added_tokens.json; do
    install -C -m 0644 "${LLAMA_SOURCE}/${tokenizer_file}" "${LLAMA_LOCAL}/${tokenizer_file}"
done

PYTHONPATH="${OVERLAY}" "${BASE_PYTHON}" - <<'PY' >"${ARTIFACT}/runtime.txt"
import braceexpand
import cv2
import flash_attn
import omegaconf
import tensorflow_io
import torch
import transformers
import webdataset

print(f"braceexpand={braceexpand.__version__ if hasattr(braceexpand, '__version__') else '0.1.7'}")
print(f"opencv={cv2.__version__}")
print(f"flash_attn={flash_attn.__version__}")
print(f"omegaconf={omegaconf.__version__}")
print(f"tensorflow_io={tensorflow_io.__version__}")
print(f"webdataset={webdataset.__version__}")
print(f"torch={torch.__version__}")
print(f"torch_cuda={torch.version.cuda}")
print(f"transformers={transformers.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}")
PY
du -sh "${OVERLAY}" >"${ARTIFACT}/size.txt"
printf 'source=%s\nlocal=%s\n' "${LLAMA_SOURCE}" "${LLAMA_LOCAL}" \
    >"${ARTIFACT}/llama-base.txt"
echo "OPENVLA_FAMILY_RUNTIME_READY overlay=${OVERLAY} artifact=${ARTIFACT}"
