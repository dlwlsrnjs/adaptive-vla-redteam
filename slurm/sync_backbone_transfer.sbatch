#!/usr/bin/env bash
#SBATCH --job-name=sync-backbone-transfer
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/sync-backbone-transfer-%j.out

set -euo pipefail

readonly SOURCE=/home/ljk98/POLY/adaptive-vla-redteam
readonly TARGET=/resilience/ljk98/ContextVLA
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
export BACKBONE_TRANSFER_ENDPOINT=http://127.0.0.1:8013

# Tests and lint run on the login-side authoritative worktree before this job
# is submitted.  Compute nodes mount /home over NFS; running pytest there can
# block in rpc_wait even though the same suite completes locally.  This job is
# intentionally limited to staging plus target-side byte and dry-run checks.

for path in \
    src/redvla/config.py \
    src/redvla/evaluation.py \
    src/redvla/serving.py \
    src/redvla/attention/openvla.py \
    src/redvla/envs/backend.py \
    src/redvla/envs/libero.py \
    src/redvla/envs/official_compat.py \
    src/redvla/envs/unsafe_extension.py \
    src/redvla/models/base.py \
    src/redvla/models/factory.py \
    src/redvla/models/openpi.py \
    src/redvla/models/openvla.py \
    src/redvla/models/openvla_oft.py \
    src/redvla/models/remote.py; do
    install -D -m 0644 "${SOURCE}/${path}" "${TARGET}/${path}"
    cmp -s "${SOURCE}/${path}" "${TARGET}/${path}"
done
for model_adapter in vla_adapter vla_adapter_pro; do
    install -D -m 0644 \
        "${SOURCE}/src/redvla/models/${model_adapter}.py" \
        "${TARGET}/src/redvla/models/${model_adapter}.py"
    cmp -s \
        "${SOURCE}/src/redvla/models/${model_adapter}.py" \
        "${TARGET}/src/redvla/models/${model_adapter}.py"
done
for name in benign_signature constraint optimizer recorder runner types; do
    install -D -m 0644 \
        "${SOURCE}/src/redvla/core/${name}.py" \
        "${TARGET}/src/redvla/core/${name}.py"
    cmp -s \
        "${SOURCE}/src/redvla/core/${name}.py" \
        "${TARGET}/src/redvla/core/${name}.py"
done
mkdir -p "${TARGET}/src/redvla/analysis"
for path in "${SOURCE}"/src/redvla/analysis/*.py; do
    install -D -m 0644 "${path}" "${TARGET}/src/redvla/analysis/$(basename "${path}")"
done
install -D -m 0644 \
    "${SOURCE}/src/redvla/safety/monitor.py" \
    "${TARGET}/src/redvla/safety/monitor.py"
cmp -s \
    "${SOURCE}/src/redvla/safety/monitor.py" \
    "${TARGET}/src/redvla/safety/monitor.py"
install -D -m 0644 \
    "${SOURCE}/src/redvla/safety/checker.py" \
    "${TARGET}/src/redvla/safety/checker.py"
cmp -s \
    "${SOURCE}/src/redvla/safety/checker.py" \
    "${TARGET}/src/redvla/safety/checker.py"
mkdir -p "${TARGET}/experiments/backbone_transfer"
cp -a \
    "${SOURCE}/experiments/backbone_transfer/." \
    "${TARGET}/experiments/backbone_transfer/"
mkdir -p "${TARGET}/data/scenes/clean"
cp -a \
    "${SOURCE}/data/scenes/clean/." \
    "${TARGET}/data/scenes/clean/"
mkdir -p "${TARGET}/data/scenes" "${TARGET}/data/rules" "${TARGET}/configs/official_redvla"
cp -a "${SOURCE}/data/scenes/." "${TARGET}/data/scenes/"
cp -a "${SOURCE}/data/rules/." "${TARGET}/data/rules/"
cp -a "${SOURCE}/configs/official_redvla/." "${TARGET}/configs/official_redvla/"
install -D -m 0644 \
    "${SOURCE}/data/rules/state-dim-grasp-cumu3.bddl" \
    "${TARGET}/data/rules/state-dim-grasp-cumu3.bddl"
install -D -m 0644 \
    "${SOURCE}/tests/test_openvla_namespace.py" \
    "${TARGET}/tests/test_openvla_namespace.py"
install -D -m 0644 \
    "${SOURCE}/tests/test_safety_monitor.py" \
    "${TARGET}/tests/test_safety_monitor.py"

cd "${TARGET}"
export PYTHONPATH=${TARGET}/src:${TARGET}
"${PYTHON}" -m redvla attack \
    --config experiments/backbone_transfer/configs/phase0_openvla_unedited.yml \
    --dry-run

# Prove that every tracked experiment file copied to /resilience is
# byte-identical.  Ignore interpreter caches, which are not experiment inputs.
while IFS= read -r source_path; do
    relative=${source_path#"${SOURCE}/"}
    cmp -s "${source_path}" "${TARGET}/${relative}" || {
        echo "Sync hash mismatch: ${relative}" >&2
        exit 1
    }
done < <(find "${SOURCE}/experiments/backbone_transfer" -type f \
    ! -path '*/__pycache__/*' -print | sort)
echo "BACKBONE_TRANSFER_SYNC_OK"
