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
fi
# A node or job cancellation can leave a valid .git directory without HEAD.
# Fetch and checkout on every invocation so the setup job is safely resumable.
git -C "${SNAPSHOT}" fetch "${LOCAL_REPO}" "${SOURCE_REVISION}"
git -C "${SNAPSHOT}" checkout --detach "${SOURCE_REVISION}"
test "$(git -C "${SNAPSHOT}" rev-parse HEAD)" = "${SOURCE_REVISION}"
echo "EXPERIMENT_SNAPSHOT_OK revision=${SOURCE_REVISION} path=${SNAPSHOT}"
