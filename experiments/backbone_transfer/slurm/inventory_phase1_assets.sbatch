#!/usr/bin/env bash
#SBATCH --job-name=bt-p1-inventory
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/home/ljk98/POLY/contextvla-artifacts/bt-p1-inventory-%j.out

set -euo pipefail

readonly OPENVLA=/resilience/ljk98/OpenVLA
readonly CHECKPOINT_ROOT=/resilience/ljk98/RedVLA/checkpoints
readonly RESILIENCE_HF_CACHE=/resilience/ljk98/RedVLA/hf-cache
readonly HOME_HF_CACHE=/home/ljk98/POLY/hf-cache
readonly DATA1=/data1/users/ljk98
readonly TARGET=/home/ljk98/POLY/contextvla-artifacts/backbone-transfer-phase1-inventory-${SLURM_JOB_ID}

mkdir -p "${TARGET}"

df -h /home/ljk98/POLY /resilience/ljk98 2>&1 \
    >"${TARGET}/filesystem-capacity.txt" || true

{
    echo "job_id=${SLURM_JOB_ID}"
    echo "host=$(hostname)"
    echo "openvla=${OPENVLA}"
    if [[ -d "${OPENVLA}/.git" ]]; then
        git -C "${OPENVLA}" rev-parse HEAD
        git -C "${OPENVLA}" status --short
    fi
} >"${TARGET}/environment.txt"

find "${OPENVLA}" -maxdepth 6 -type f \
    \( -iname '*train*.py' -o -iname '*finetun*.py' -o \
       -iname '*llm*.py' -o -iname '*backbone*.py' -o \
       -iname '*prismatic*.py' -o -name 'config.json' \) \
    -printf '%P\n' | sort >"${TARGET}/openvla-relevant-files.txt"

rg -n --glob '*.py' \
    'Llama|LLaMa|Mistral|Qwen|Gemma|llm_backbone|LLMBackbone|action_token|vocab_size' \
    "${OPENVLA}/prismatic" \
    >"${TARGET}/openvla-backbone-symbols.txt" || true

find "${CHECKPOINT_ROOT}" -maxdepth 5 -type f \
    \( -name config.json -o -name dataset_statistics.json -o \
       -name '*.safetensors.index.json' -o -name tokenizer_config.json \) \
    -printf '%p\n' | sort >"${TARGET}/checkpoint-metadata-files.txt" || true

find "${CHECKPOINT_ROOT}" -maxdepth 4 -type d \
    -printf '%p\n' | sort >"${TARGET}/checkpoint-directories.txt" || true

find "${DATA1}" -maxdepth 5 -type d \
    \( -iname '*mistral*' -o -iname '*openvla*' -o -iname '*llama*' -o \
       -iname '*qwen*' -o -iname '*gemma*' \) \
    -printf '%p\n' | sort >"${TARGET}/data1-model-directories.txt" || true

for cache in "${RESILIENCE_HF_CACHE}" "${HOME_HF_CACHE}"; do
    if [[ -d "${cache}" ]]; then
        find "${cache}" -maxdepth 4 -type d \
            \( -iname '*mistral*' -o -iname '*openvla*' -o \
               -iname '*llama*' -o -iname '*qwen*' -o -iname '*gemma*' \) \
            -printf '%p\n'
    fi
done | sort -u >"${TARGET}/hf-model-directories.txt"

find /resilience/ljk98 -maxdepth 6 -type d \
    \( -iname '*libero*' -o -iname '*rlds*' -o -iname '*open*x*' -o \
       -iname '*oxe*' -o -iname '*dataset*' \) \
    -printf '%p\n' | sort -u >"${TARGET}/dataset-directories.txt" || true

while IFS= read -r metadata; do
    relative=${metadata#${CHECKPOINT_ROOT}/}
    destination="${TARGET}/checkpoint-metadata/${relative}"
    mkdir -p "$(dirname "${destination}")"
    cp -a "${metadata}" "${destination}"
done <"${TARGET}/checkpoint-metadata-files.txt"

for path in \
    prismatic/conf \
    prismatic/models/backbones/llm \
    prismatic/models/load.py \
    prismatic/models/materialize.py \
    prismatic/models/registry.py \
    prismatic/models/vlas \
    prismatic/extern/hf \
    prismatic/vla/action_tokenizer.py \
    prismatic/vla/materialize.py \
    vla-scripts; do
    if [[ -e "${OPENVLA}/${path}" ]]; then
        mkdir -p "${TARGET}/openvla-source/$(dirname "${path}")"
        cp -a "${OPENVLA}/${path}" "${TARGET}/openvla-source/${path}"
    fi
done

du -sh "${TARGET}" >"${TARGET}/artifact-size.txt"
echo "BACKBONE_TRANSFER_PHASE1_INVENTORY_OK target=${TARGET}"
