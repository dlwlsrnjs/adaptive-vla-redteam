#!/usr/bin/env bash
#SBATCH --job-name=bt-src300-setup
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-src300-setup-%j.out

set -euo pipefail

: "${SOURCE_REVISION:?Set SOURCE_REVISION to the committed experiment revision}"
readonly SNAPSHOT=/resilience/ljk98/ContextVLA-snapshots/${SOURCE_REVISION}
readonly LOCAL_REPO=/home/ljk98/POLY/adaptive-vla-redteam
readonly OPENVLA_ROOT=/resilience/ljk98/OpenVLA
readonly CHECKPOINT=/resilience/ljk98/RedVLA/checkpoints/runtime/OpenVLA-7B-LIBERO-Object
readonly REPO_ID=openvla/openvla-7b-finetuned-libero-object
readonly PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python

mkdir -p /resilience/ljk98/ContextVLA/logs "$(dirname "${SNAPSHOT}")" "$(dirname "${CHECKPOINT}")"
if [[ ! -d "${SNAPSHOT}/.git" ]]; then
    git clone --no-checkout "${LOCAL_REPO}" "${SNAPSHOT}"
    git -C "${SNAPSHOT}" checkout --detach "${SOURCE_REVISION}"
fi
test "$(git -C "${SNAPSHOT}" rev-parse HEAD)" = "${SOURCE_REVISION}"

"${PYTHON}" - "${REPO_ID}" "${CHECKPOINT}" "${OPENVLA_ROOT}" <<'PY'
from __future__ import annotations

from datetime import datetime, timezone
from huggingface_hub import HfApi, snapshot_download
import json
from pathlib import Path
import subprocess
import sys

repo_id, destination, source_root = sys.argv[1:]
info = HfApi().model_info(repo_id)
snapshot_download(repo_id=repo_id, revision=info.sha, local_dir=destination)
payload = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "repository": repo_id,
    "revision": info.sha,
    "source_repository": "https://github.com/openvla/openvla.git",
    "source_revision": subprocess.check_output(
        ["git", "-C", source_root, "rev-parse", "HEAD"], text=True
    ).strip(),
}
Path(destination, "contextvla_provenance.json").write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(json.dumps(payload, sort_keys=True))
PY

test -f "${CHECKPOINT}/config.json"
test -f "${CHECKPOINT}/dataset_statistics.json"
du -sh "${SNAPSHOT}" "${CHECKPOINT}"
echo "SOURCE_EXPANSION_SETUP_OK revision=${SOURCE_REVISION} checkpoint=${CHECKPOINT}"
