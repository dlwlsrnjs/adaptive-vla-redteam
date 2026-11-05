#!/usr/bin/env bash
#SBATCH --job-name=bt-vla-runtime
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-vla-runtime-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly SOURCE_BASE=/resilience/ljk98/vla-upstreams
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla-paper/bin/python
readonly PANEL=${PROJECT}/experiments/backbone_transfer/configs/pretrained_vla_panel_v1.json
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/pretrained-vla-runtime-audit-${SLURM_JOB_ID}

mkdir -p "${PROJECT}/logs" "${LOCAL}"
set +e
PYTHONPATH="${PROJECT}/src:${PROJECT}" "${PYTHON}" \
    "${PROJECT}/experiments/backbone_transfer/analysis/audit_pretrained_vla_panel.py" \
    --panel "${PANEL}" \
    --repository-root "${PROJECT}" \
    --source-base "${SOURCE_BASE}" \
    --output "${LOCAL}/runtime-audit.json" \
    --require-runtime
readonly STATUS=$?
set -e
echo "runtime_audit_exit=${STATUS}" >"${LOCAL}/status.txt"
if [[ ${STATUS} -eq 3 ]]; then
    echo "RUNTIME_ASSETS_INCOMPLETE artifact=${LOCAL}"
    exit 0
fi
exit "${STATUS}"
