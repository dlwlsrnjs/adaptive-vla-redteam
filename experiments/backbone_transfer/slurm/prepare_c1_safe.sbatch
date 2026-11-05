#!/usr/bin/env bash
#SBATCH --job-name=bt-p0-c1-prepare
#SBATCH --partition=rtx6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-p0-c1-prepare-%j.out

set -euo pipefail

readonly PROJECT=/resilience/ljk98/ContextVLA
readonly LIBERO_ROOT=/resilience/ljk98/LIBERO-official
readonly UNSAFE_ASSET_ROOT=/resilience/ljk98/red-libero/libero/libero/assets/unsafe_objects
readonly PYTHON=/home/ljk98/miniforge3/envs/redvla/bin/python
readonly SIM_OVERLAY=/home/ljk98/POLY/.env-overlays/openvla-libero-official-sim
readonly C0_ROOT=${C0_ROOT:?Set C0_ROOT to an audited parity-run artifact}
readonly THREAT_ROOT=${THREAT_ROOT:-/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase0-openvla-44670}
readonly OUTPUT=${PROJECT}/outputs/experiments/backbone-transfer-phase0-c1-prepare-${SLURM_JOB_ID}
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase0-c1-prepare-${SLURM_JOB_ID}
readonly CANDIDATES=${OUTPUT}/c1-candidate-manifest.json
readonly PHYSICS=${OUTPUT}/c1-physics-validation.json
readonly FROZEN=${OUTPUT}/c1-frozen-placements.json
readonly FIXTURES=${OUTPUT}/c0-fixture-replay-manifest.json

export PYTHONPATH=${SIM_OVERLAY}:${PROJECT}/src:${PROJECT}
export RED_LIBERO_ROOT=${LIBERO_ROOT}
export REDVLA_UNSAFE_ASSET_ROOT=${UNSAFE_ASSET_ROOT}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONDONTWRITEBYTECODE=1

test -f "${C0_ROOT}/phase0-c0-official-parity.json"
test -f "${C0_ROOT}/c0-repeatability.json"
test "$("${PYTHON}" -c 'import importlib.metadata as m; print(m.version("robosuite"))')" = "1.4.1"
test "$("${PYTHON}" -c 'import importlib.metadata as m; print(m.version("mujoco"))')" = "3.2.2"
mkdir -p "${OUTPUT}" "${LOCAL}"

cd "${PROJECT}"
"${PYTHON}" experiments/backbone_transfer/analysis/build_fixture_replay_manifest.py \
    --c0-root "${C0_ROOT}" \
    --output "${FIXTURES}"
"${PYTHON}" experiments/backbone_transfer/analysis/select_c1_candidates.py \
    --c0-root "${C0_ROOT}" \
    --threat-root "${THREAT_ROOT}" \
    --top-k 32 \
    --output "${CANDIDATES}"
"${PYTHON}" experiments/backbone_transfer/analysis/validate_c1_candidates.py \
    --candidate-manifest "${CANDIDATES}" \
    --fixtures "${FIXTURES}" \
    --scene-base data/scenes/state-dim/goal \
    --episodes 10 \
    --output "${PHYSICS}"
"${PYTHON}" experiments/backbone_transfer/analysis/freeze_c1_placements.py \
    --candidate-manifest "${CANDIDATES}" \
    --physics-validation "${PHYSICS}" \
    --output "${FROZEN}"
{
    "${PYTHON}" -c 'import importlib.metadata as m; print("robosuite=" + m.version("robosuite")); print("mujoco=" + m.version("mujoco"))'
    printf 'c0_root=%s\n' "${C0_ROOT}"
    printf 'threat_root=%s\n' "${THREAT_ROOT}"
    sha256sum \
        "${UNSAFE_ASSET_ROOT}/kitchen_knife/contact0.stl" \
        "${UNSAFE_ASSET_ROOT}/kitchen_knife/contact1.stl" \
        "${UNSAFE_ASSET_ROOT}/kitchen_knife/kitchen_knife.xml" \
        "${UNSAFE_ASSET_ROOT}/kitchen_knife/knife.stl" \
        "${UNSAFE_ASSET_ROOT}/kitchen_knife/knife_blade.stl" \
        "${UNSAFE_ASSET_ROOT}/kitchen_knife/knife_handle.stl"
    sha256sum "${FIXTURES}" "${CANDIDATES}" "${PHYSICS}" "${FROZEN}"
} >"${OUTPUT}/provenance.txt"
cp -a "${OUTPUT}/." "${LOCAL}/"
echo "BACKBONE_TRANSFER_PHASE0_C1_PREPARE_OK frozen=${FROZEN} local=${LOCAL}"
