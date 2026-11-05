#!/usr/bin/env bash
#SBATCH --job-name=collect-expA-logs
#SBATCH --partition=rtx6000
#SBATCH --nodelist=rtx6000-0
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=/resilience/ljk98/ContextVLA/artifacts/collect-expA-logs-%j.out

set -euo pipefail

readonly SOURCE=/resilience/ljk98/ContextVLA/logs
readonly TARGET=/resilience/ljk98/ContextVLA/artifacts/job-logs

mkdir -p "${TARGET}"
IFS=',' read -ra requested <<< "${JOB_IDS:?Set JOB_IDS to comma-separated Slurm IDs}"
for job_id in "${requested[@]}"; do
    if [[ ! "${job_id}" =~ ^[0-9]+$ ]]; then
        echo "Invalid job ID: ${job_id}" >&2
        exit 2
    fi
    find "${SOURCE}" -maxdepth 1 -type f -name "*-${job_id}.out" \
        -exec cp -a {} "${TARGET}/" \;
done

echo "COLLECTED_LOGS target=${TARGET} jobs=${JOB_IDS}"
