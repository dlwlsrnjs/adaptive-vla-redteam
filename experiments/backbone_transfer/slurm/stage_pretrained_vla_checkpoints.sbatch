#!/usr/bin/env bash
#SBATCH --job-name=bt-stage-vla
#SBATCH --partition=all
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-3%1
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-stage-vla-%A_%a.out

set -euo pipefail

readonly STORAGE_ROOT=/resilience/ljk98
readonly PROJECT=${STORAGE_ROOT}/ContextVLA
readonly SOURCE_ROOT=${STORAGE_ROOT}/vla-upstreams
readonly CHECKPOINT_ROOT=${STORAGE_ROOT}/RedVLA/checkpoints/runtime
readonly HF_HOME_ROOT=${STORAGE_ROOT}/RedVLA/hf-cache
readonly UV_CACHE_ROOT=${STORAGE_ROOT}/envs/uv-cache
readonly HF_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python

mkdir -p "${CHECKPOINT_ROOT}" "${HF_HOME_ROOT}" "${UV_CACHE_ROOT}" \
    "${PROJECT}/logs"
test -w "${STORAGE_ROOT}"
test "$(findmnt -T "${STORAGE_ROOT}" -n -o TARGET)" = /resilience

export HF_HOME=${HF_HOME_ROOT}
export UV_CACHE_DIR=${UV_CACHE_ROOT}
export PYTHONDONTWRITEBYTECODE=1

case "${SLURM_ARRAY_TASK_ID}" in
    0)
        readonly MODEL_ID=openvla-oft-7b
        readonly DESTINATION=${CHECKPOINT_ROOT}/OpenVLA-OFT-LIBERO-Goal
        "${HF_PYTHON}" "${PROJECT}/experiments/backbone_transfer/analysis/stage_pretrained_checkpoint.py" \
            --repo-id moojink/openvla-7b-oft-finetuned-libero-goal \
            --destination "${DESTINATION}" \
            --required-file config.json \
            --required-file dataset_statistics.json
        ;;
    1)
        readonly MODEL_ID=vla-adapter-pro-0.5b
        readonly DESTINATION=${CHECKPOINT_ROOT}/VLA-Adapter-Pro-LIBERO-Goal
        "${HF_PYTHON}" "${PROJECT}/experiments/backbone_transfer/analysis/stage_pretrained_checkpoint.py" \
            --repo-id VLA-Adapter/LIBERO-Goal-Pro \
            --destination "${DESTINATION}" \
            --required-file config.json \
            --required-file dataset_statistics.json
        ;;
    2|3)
        if [[ "${SLURM_ARRAY_TASK_ID}" -eq 2 ]]; then
            readonly MODEL_ID=pi0-3b
            readonly CHECKPOINT_NAME=pi0_libero
        else
            readonly MODEL_ID=pi05-3b
            readonly CHECKPOINT_NAME=pi05_libero
        fi
        readonly DESTINATION=${CHECKPOINT_ROOT}/${CHECKPOINT_NAME}
        if [[ -d "${DESTINATION}" ]]; then
            test -f "${DESTINATION}/assets/physical-intelligence/libero/norm_stats.json"
            test -d "${DESTINATION}/params"
        else
            readonly CACHE_ROOT=${CHECKPOINT_ROOT}/.openpi-stage-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
            test ! -e "${CACHE_ROOT}"
            export OPENPI_DATA_HOME=${CACHE_ROOT}
            cd "${SOURCE_ROOT}/openpi"
            readonly DOWNLOADED=$(uv run --frozen python -c \
                "from openpi.shared.download import maybe_download; print(maybe_download('gs://openpi-assets/checkpoints/${CHECKPOINT_NAME}'))")
            test -d "${DOWNLOADED}"
            test -f "${DOWNLOADED}/assets/physical-intelligence/libero/norm_stats.json"
            test -d "${DOWNLOADED}/params"
            mv "${DOWNLOADED}" "${DESTINATION}"
            "${HF_PYTHON}" -c \
                'import json, pathlib, sys; pathlib.Path(sys.argv[1]).write_text(json.dumps({"schema_version": 1, "source": sys.argv[2], "policy_config": sys.argv[3]}, indent=2) + "\n")' \
                "${DESTINATION}/source-provenance.json" \
                "gs://openpi-assets/checkpoints/${CHECKPOINT_NAME}" \
                "${CHECKPOINT_NAME}"
        fi
        ;;
    *) exit 2 ;;
esac

test "${DESTINATION#${STORAGE_ROOT}/}" != "${DESTINATION}"
du -sh "${DESTINATION}"
df -h "${STORAGE_ROOT}"
echo "PRETRAINED_CHECKPOINT_READY model_id=${MODEL_ID} destination=${DESTINATION}"
