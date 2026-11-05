#!/usr/bin/env python3
"""Stage one public Hugging Face VLA checkpoint with pinned provenance."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--required-file", action="append", default=[])
    args = parser.parse_args()

    destination = args.destination.resolve()
    if destination.exists():
        missing = [name for name in args.required_file if not (destination / name).is_file()]
        if missing:
            raise RuntimeError(
                f"Refusing to overwrite incomplete destination {destination}: {missing}"
            )
        print(json.dumps({"status": "already_ready", "destination": str(destination)}))
        return

    job_id = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    partial = destination.with_name(f"{destination.name}.partial-{job_id}")
    if partial.exists():
        raise RuntimeError(f"Partial destination already exists: {partial}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(args.repo_id)
    snapshot_download(
        repo_id=args.repo_id,
        revision=info.sha,
        local_dir=partial,
        max_workers=4,
    )
    missing = [name for name in args.required_file if not (partial / name).is_file()]
    if missing:
        raise RuntimeError(f"Downloaded checkpoint is missing required files: {missing}")
    provenance = {
        "schema_version": 1,
        "source": "huggingface",
        "repo_id": args.repo_id,
        "revision": info.sha,
        "required_files": args.required_file,
    }
    (partial / "source-provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    partial.rename(destination)
    print(
        json.dumps(
            {
                "status": "staged",
                "destination": str(destination),
                **provenance,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
