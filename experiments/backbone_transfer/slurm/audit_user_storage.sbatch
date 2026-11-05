#!/usr/bin/env bash
#SBATCH --job-name=bt-storage-audit
#SBATCH --partition=all
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=/resilience/ljk98/ContextVLA/artifacts/storage-audit-%j.out

set -euo pipefail

date -u '+utc=%Y-%m-%dT%H:%M:%SZ'
hostname
id
findmnt -rn -o TARGET,SOURCE,FSTYPE,OPTIONS

for path in \
    /home/ljk98/POLY \
    /data1/users/ljk98 \
    /data1/ljk98 \
    /data/users/ljk98 \
    /scratch/ljk98 \
    /resilience/ljk98 \
    /deepfake/ljk98; do
    if [[ -e "${path}" ]]; then
        echo "candidate=${path}"
        stat -c 'mode=%A owner=%U group=%G path=%n' "${path}"
        if [[ -w "${path}" ]]; then
            echo 'writable=true'
        else
            echo 'writable=false'
        fi
        findmnt -T "${path}" -n -o TARGET,SOURCE,FSTYPE,OPTIONS
        df -hT "${path}"
        df -ih "${path}"
        timeout 20s du -sh "${path}" 2>/dev/null || echo 'usage_scan=timed_out'
    else
        echo "candidate=${path} exists=false"
    fi
done

for root in /data1 /data /scratch /resilience /deepfake; do
    if [[ -d "${root}" ]]; then
        timeout 20s find "${root}" -maxdepth 4 -type d -name ljk98 -print \
            2>/dev/null || true
    fi
done
