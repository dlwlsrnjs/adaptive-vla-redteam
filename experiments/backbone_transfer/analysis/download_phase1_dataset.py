#!/usr/bin/env python3
"""Download and inventory the frozen Phase 1 LIBERO RLDS dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


EXPECTED_DATASETS = (
    "libero_spatial_no_noops",
    "libero_object_no_noops",
    "libero_goal_no_noops",
    "libero_10_no_noops",
)


def inventory_dataset(root: Path, revision: str) -> dict:
    files = [path for path in root.rglob("*") if path.is_file()]
    tfrecords = [path for path in files if "tfrecord" in path.name.lower()]
    datasets = {
        name: {
            "present": (root / name).is_dir(),
            "tfrecord_files": sum(
                1 for path in tfrecords if (root / name) in path.parents
            ),
        }
        for name in EXPECTED_DATASETS
    }
    return {
        "schema_version": 1,
        "repository": "openvla/modified_libero_rlds",
        "repository_type": "dataset",
        "revision": revision,
        "root": str(root),
        "valid": all(item["present"] for item in datasets.values())
        and all(item["tfrecord_files"] > 0 for item in datasets.values()),
        "datasets": datasets,
        "file_count": len(files),
        "tfrecord_file_count": len(tfrecords),
        "total_bytes": sum(path.stat().st_size for path in files),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    repo_id = "openvla/modified_libero_rlds"
    info = HfApi().repo_info(repo_id, repo_type="dataset")
    revision = info.sha
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=args.destination,
        max_workers=4,
    )
    manifest = inventory_dataset(args.destination, revision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    if not manifest["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
