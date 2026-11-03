#!/usr/bin/env bash
#SBATCH --job-name=bt-snapshot
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-snapshot-%j.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
readonly SNAPSHOT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly LOCAL_REPO=/home/ljk98/POLY/adaptive-vla-redteam

mkdir -p /resilience/ljk98/ContextVLA/logs "$(dirname "${SNAPSHOT}")"
if [[ ! -d "${SNAPSHOT}/.git" ]]; then
    git clone --no-checkout "${LOCAL_REPO}" "${SNAPSHOT}"
    git -C "${SNAPSHOT}" checkout --detach "${SOURCE_REVISION}"
fi
test "$(git -C "${SNAPSHOT}" rev-parse HEAD)" = "${SOURCE_REVISION}"
echo "EXPERIMENT_SNAPSHOT_OK revision=${SOURCE_REVISION} path=${SNAPSHOT}"
