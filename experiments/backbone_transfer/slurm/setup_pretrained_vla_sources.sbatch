#!/usr/bin/env bash
#SBATCH --job-name=bt-vla-sources
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-vla-sources-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly SOURCE_BASE=/resilience/ljk98/vla-upstreams
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly PANEL=${PROJECT}/experiments/backbone_transfer/configs/pretrained_vla_panel_v1.json
readonly LOCAL=/home/ljk98/POLY/contextvla-artifacts/pretrained-vla-source-audit-${SLURM_JOB_ID}

mkdir -p "${PROJECT}/logs" "${SOURCE_BASE}" "${LOCAL}"

sync_source() {
    local name=$1
    local url=$2
    local revision=$3
    local destination=${SOURCE_BASE}/${name}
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
}

sync_source RedVLA https://github.com/Ethyn13/RedVLA.git 9120429a5140f27e7981fb33b8ed9861320e25f1
sync_source red-libero https://github.com/Ethyn13/red-libero.git 344aa83c684064c772cef2571a76686b68853f96
sync_source openvla https://github.com/openvla/openvla.git c8f03f48af692657d3060c19588038c7220e9af9
sync_source openvla-oft https://github.com/moojink/openvla-oft.git e4287e94541f459edc4feabc4e181f537cd569a8
sync_source VLA-Adapter https://github.com/OpenHelix-Team/VLA-Adapter.git 23fa0c9c159e2aa04341cdd3e924f44061311060
sync_source openpi https://github.com/Physical-Intelligence/openpi.git 215abfb217dbac7d5f1273282331b9b1866c0479

PYTHONPATH="${PROJECT}/src:${PROJECT}" "${PYTHON}" \
    "${PROJECT}/experiments/backbone_transfer/analysis/audit_pretrained_vla_panel.py" \
    --panel "${PANEL}" \
    --repository-root "${PROJECT}" \
    --source-base "${SOURCE_BASE}" \
    --output "${LOCAL}/source-audit.json"

df -h /resilience/ljk98 /data1/users/ljk98 >"${LOCAL}/capacity.txt" 2>&1 || true
du -sh "${SOURCE_BASE}" >"${LOCAL}/source-size.txt"
echo "PRETRAINED_VLA_SOURCE_AUDIT_OK artifact=${LOCAL}"
