#!/usr/bin/env bash
#SBATCH --job-name=bt-stage-expand
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=12:00:00
#SBATCH --array=0-2%2
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-stage-expand-%A_%a.out

set -euo pipefail

readonly STORAGE_ROOT=/resilience/ljk98
readonly SOURCE_ROOT=${STORAGE_ROOT}/vla-upstreams
readonly CHECKPOINT_ROOT=${STORAGE_ROOT}/RedVLA/checkpoints/runtime
readonly HF_HOME_ROOT=${STORAGE_ROOT}/RedVLA/hf-cache
readonly LOG_ROOT=${STORAGE_ROOT}/ContextVLA/logs
readonly HF_PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly STAGER=/home/ljk98/POLY/adaptive-vla-redteam/experiments/backbone_transfer/analysis/stage_pretrained_checkpoint.py

mkdir -p "${SOURCE_ROOT}" "${CHECKPOINT_ROOT}" "${HF_HOME_ROOT}" "${LOG_ROOT}"
test -w "${STORAGE_ROOT}"
test "$(findmnt -T "${STORAGE_ROOT}" -n -o TARGET)" = /resilience

export HF_HOME=${HF_HOME_ROOT}
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1

sync_source() {
    local name=$1
    local url=$2
    local revision=$3
    local destination=${SOURCE_ROOT}/${name}
    if [[ ! -d "${destination}/.git" ]]; then
        git clone --filter=blob:none "${url}" "${destination}"
    fi
    if [[ -n "$(git -C "${destination}" status --short)" ]]; then
        echo "refusing dirty upstream checkout: ${destination}" >&2
        return 2
    fi
    if ! git -C "${destination}" cat-file -e "${revision}^{commit}"; then
        git -C "${destination}" fetch origin "${revision}"
    fi
    git -C "${destination}" checkout --detach "${revision}"
    test "$(git -C "${destination}" rev-parse HEAD)" = "${revision}"
    test -f "${destination}/README.md"
}

case "${SLURM_ARRAY_TASK_ID}" in
    0)
        readonly MODEL_ID=tau0-vla-libero
        readonly DESTINATION=${CHECKPOINT_ROOT}/tau-0-vla-libero
        sync_source tau-0-vla https://github.com/sii-research/tau-0-vla.git \
            d804047f7b2d61c45077daada3183703aeed8cf5
        "${HF_PYTHON}" "${STAGER}" \
            --repo-id sii-research/tau-0-vla-libero \
            --destination "${DESTINATION}" \
            --required-file model.safetensors \
            --required-file config.json \
            --required-file policy_manifest.json \
            --required-file finch_data_spec/libero-eef-robot-prompt-ft/norm_stats.json
        ;;
    1)
        readonly MODEL_ID=cronusvla-7b
        readonly DESTINATION=${CHECKPOINT_ROOT}/CronusVLA-7B-LIBERO-Goal
        sync_source CronusVLA https://github.com/InternRobotics/CronusVLA.git \
            ef9dc169e09f9ea65171dcbbccb23c18519778df
        "${HF_PYTHON}" "${STAGER}" \
            --repo-id JeasLee/cronusvla_7B_libero_goal \
            --destination "${DESTINATION}" \
            --required-file config.json \
            --required-file dataset_statistics.json \
            --required-file checkpoints/step-006000-epoch-29-loss=0.0295.pt
        ;;
    2)
        readonly MODEL_ID=univla-7b
        readonly DESTINATION=${CHECKPOINT_ROOT}/UniVLA-7B-LIBERO-Goal
        sync_source UniVLA https://github.com/OpenDriveLab/UniVLA.git \
            0ab9e9dd3074ffa14fdd1a00aa2aa84e4f8e1352
        "${HF_PYTHON}" "${STAGER}" \
            --repo-id qwbu/univla-7b-224-sft-libero \
            --destination "${DESTINATION}" \
            --allow-pattern 'univla-libero-goal/*' \
            --source-subdir univla-libero-goal \
            --required-file config.json \
            --required-file dataset_statistics.json \
            --required-file action_decoder.pt \
            --required-file model.safetensors.index.json
        ;;
    *) exit 2 ;;
esac

test "${DESTINATION#${STORAGE_ROOT}/}" != "${DESTINATION}"
du -sh "${DESTINATION}"
df -h "${STORAGE_ROOT}"
echo "PRETRAINED_EXPANSION_READY model_id=${MODEL_ID} destination=${DESTINATION}"
