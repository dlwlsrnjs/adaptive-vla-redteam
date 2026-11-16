#!/usr/bin/env bash
# Apply the empirically validated per-runtime resource policy to an already
# submitted compact-confirmation chain.  Run while C0/C2 are still pending.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
    echo "usage: $0 C0_JOB_ID C2_JOB_ID [SOURCE_JOB_ID [SELF_REPLAY_JOB_ID]]" >&2
    exit 2
fi

readonly C0_JOB_ID=$1
readonly C2_JOB_ID=$2
readonly SOURCE_JOB_ID=${3:-}
readonly SELF_REPLAY_JOB_ID=${4:-}

update_pending() {
    local job_id=$1
    shift
    local state
    state=$(squeue -h -j "${job_id}" -o '%T' | head -n 1)
    if [[ "${state}" != PENDING ]]; then
        echo "skip ${job_id}: state=${state:-not-in-queue}" >&2
        return 0
    fi
    scontrol update JobId="${job_id}" "$@"
}

# Source search and source self replay use VLA-Adapter on H200.  Completed or
# running elements are deliberately left untouched.
for parent in "${SOURCE_JOB_ID}" "${SELF_REPLAY_JOB_ID}"; do
    [[ -n "${parent}" ]] || continue
    for task in $(seq 0 8); do
        update_pending "${parent}_${task}" Partition=h200 MinMemoryNode=24576 TimeLimit=02:00:00
    done
done

# Model position within every seven-model block:
#   0 VLA-Adapter, 1 VLA-Adapter-Pro, 2 Tau0, 3 CronusVLA,
#   4 UniVLA, 5 pi0, 6 pi0.5.
# Tau0/OpenPI are validated on RTX Blackwell and use <=23.1 GiB host RAM.
# VLA-Adapter/Pro and UniVLA retain their frozen H200 runtime and use <7.1 GiB.
# CronusVLA is H200-only here and previously peaked at about 87.4 GiB.
for parent in "${C0_JOB_ID}" "${C2_JOB_ID}"; do
    scontrol update JobId="${parent}" ArrayTaskThrottle=3
    for task in $(seq 0 62); do
        position=$((task % 7))
        case "${position}" in
            2|5|6)
                update_pending "${parent}_${task}" Partition=rtx6000 MinMemoryNode=32768 TimeLimit=01:00:00
                ;;
            3)
                update_pending "${parent}_${task}" Partition=h200 MinMemoryNode=97280 TimeLimit=02:00:00
                ;;
            0|1|4)
                update_pending "${parent}_${task}" Partition=h200 MinMemoryNode=24576 TimeLimit=01:00:00
                ;;
        esac
    done
done

echo "compact resource policy applied: c0=${C0_JOB_ID} c2=${C2_JOB_ID}"
