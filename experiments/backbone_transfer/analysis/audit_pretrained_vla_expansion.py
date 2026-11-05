#!/usr/bin/env python3
"""Audit an atomically staged pretrained-VLA expansion."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


def git_revision(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def audit(manifest: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for model in manifest["models"]:
        source_path = Path(model["source_path"])
        runtime_path = Path(model["runtime_path"])
        observed_revision = git_revision(source_path)
        missing = [
            relative
            for relative in model["checkpoint_required_files"]
            if not (runtime_path / relative).is_file()
        ]
        provenance_path = runtime_path / "source-provenance.json"
        provenance = (
            json.loads(provenance_path.read_text(encoding="utf-8"))
            if provenance_path.is_file()
            else None
        )
        expected_repo = model["checkpoint_uri"].removeprefix("hf://").split("/", 2)
        expected_repo_id = "/".join(expected_repo[:2])
        ready = (
            observed_revision == model["source_revision"]
            and not missing
            and provenance is not None
            and provenance.get("repo_id") == expected_repo_id
            and bool(provenance.get("revision"))
        )
        rows.append(
            {
                "model_id": model["id"],
                "source_path": str(source_path),
                "expected_source_revision": model["source_revision"],
                "observed_source_revision": observed_revision,
                "runtime_path": str(runtime_path),
                "missing_files": missing,
                "checkpoint_revision": provenance.get("revision") if provenance else None,
                "checkpoint_bytes": directory_bytes(runtime_path) if runtime_path.is_dir() else 0,
                "ready": ready,
            }
        )
    return {
        "schema_version": 1,
        "expansion_id": manifest["expansion_id"],
        "target_model_count": manifest["target_model_count"],
        "expansion_model_count": len(rows),
        "ready_count": sum(row["ready"] for row in rows),
        "models": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = audit(manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["ready_count"] != report["expansion_model_count"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
