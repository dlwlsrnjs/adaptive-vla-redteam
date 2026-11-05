#!/usr/bin/env bash
#SBATCH --job-name=bt-migrate-store
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-migrate-store-%j.out

set -euo pipefail

readonly STORAGE_ROOT=/resilience/ljk98
readonly HOME_ARTIFACTS=/home/ljk98/POLY/contextvla-artifacts
readonly ARTIFACTS=${STORAGE_ROOT}/ContextVLA/artifacts
readonly HOME_HF_CACHE=/home/ljk98/POLY/hf-cache
readonly HF_CACHE=${STORAGE_ROOT}/RedVLA/hf-cache

test -d "${STORAGE_ROOT}"
test -w "${STORAGE_ROOT}"
test "$(findmnt -T "${STORAGE_ROOT}" -n -o TARGET)" = /resilience
mkdir -p "${ARTIFACTS}" "${HF_CACHE}" "${STORAGE_ROOT}/ContextVLA/logs"

if [[ -d "${HOME_ARTIFACTS}" ]]; then
    rsync -a --human-readable --info=stats2 "${HOME_ARTIFACTS}/" "${ARTIFACTS}/"
    test -z "$(rsync -ani "${HOME_ARTIFACTS}/" "${ARTIFACTS}/")"
fi

if [[ -d "${HOME_HF_CACHE}" ]]; then
    rsync -a --human-readable --info=stats2 "${HOME_HF_CACHE}/" "${HF_CACHE}/"
    test -z "$(rsync -ani "${HOME_HF_CACHE}/" "${HF_CACHE}/")"
fi

find "${ARTIFACTS}" -type f -printf '%s\n' | awk \
    '{bytes += $1; files += 1} END {printf "artifact_files=%d artifact_bytes=%d\n", files, bytes}'
df -h "${STORAGE_ROOT}"
echo "VLA_STORAGE_MIGRATION_OK artifacts=${ARTIFACTS} hf_cache=${HF_CACHE}"
