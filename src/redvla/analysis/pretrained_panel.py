"""Validation helpers for the heterogeneous pretrained-VLA panel.

This module audits provenance and local runtime assets.  A public checkpoint
reference is not treated as a runnable model until its source checkout,
weights, adapter, and suite-specific normalization files are present.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


SUPPORTED_TRANSPORTS = {"http", "websocket"}


def load_panel(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_panel(payload)
    return payload


def validate_panel(panel: dict[str, Any]) -> None:
    if panel.get("schema_version") != 1:
        raise ValueError("pretrained panel requires schema_version=1")
    if not str(panel.get("panel_id", "")).strip():
        raise ValueError("pretrained panel requires panel_id")
    models = panel.get("models")
    if not isinstance(models, list) or len(models) < 2:
        raise ValueError("pretrained panel requires at least two models")

    seen: set[str] = set()
    for model in models:
        if not isinstance(model, dict):
            raise ValueError("every panel model must be an object")
        model_id = str(model.get("id", "")).strip()
        if not model_id or model_id in seen:
            raise ValueError(f"duplicate or empty model id: {model_id!r}")
        seen.add(model_id)
        if model.get("transport") not in SUPPORTED_TRANSPORTS:
            raise ValueError(f"unsupported transport for {model_id}")
        for section in ("source", "checkpoint"):
            if not isinstance(model.get(section), dict):
                raise ValueError(f"{model_id} requires {section}")
        source = model["source"]
        required_source = {"repo", "checkout", "revision", "required_paths"}
        if required_source - set(source):
            raise ValueError(f"{model_id} has incomplete source provenance")
        revision = str(source["revision"])
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError(f"{model_id} source revision must be a full git SHA")
        checkpoint = model["checkpoint"]
        required_checkpoint = {"uri", "runtime_path", "required_files"}
        if required_checkpoint - set(checkpoint):
            raise ValueError(f"{model_id} has incomplete checkpoint provenance")
        uri = str(checkpoint["uri"])
        if not uri.startswith(("hf://", "gs://")):
            raise ValueError(f"{model_id} checkpoint URI must be hf:// or gs://")
        if not model.get("upstream_checkpoint_public", False):
            raise ValueError(f"{model_id} does not declare a public checkpoint")


def _git_revision(checkout: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _files_status(root: Path, required: list[str]) -> tuple[bool, list[str]]:
    missing = [relative for relative in required if not (root / relative).is_file()]
    return not missing, missing


def audit_panel(
    panel: dict[str, Any],
    *,
    repository_root: str | Path,
    source_base: str | Path | None = None,
) -> dict[str, Any]:
    """Audit source mirrors, adapters, and visible runtime checkpoints."""
    validate_panel(panel)
    root = Path(repository_root).resolve()
    external_source_base = Path(source_base).resolve() if source_base else None
    adapter_root = root / "src" / "redvla" / "models"
    adapter_modules = {
        "openvla": "openvla.py",
        "openvla-oft": "openvla_oft.py",
        "vla-adapter": "vla_adapter.py",
        "vla-adapter-pro": "vla_adapter_pro.py",
        "openpi": "openpi.py",
        "tau0": "tau0.py",
        "cronusvla": "cronusvla.py",
        "univla": "univla.py",
    }
    reports = []
    for model in panel["models"]:
        source = model["source"]
        checkout = (
            external_source_base / Path(source["checkout"]).name
            if external_source_base
            else root / source["checkout"]
        )
        source_revision = _git_revision(checkout)
        source_files_ok, source_files_missing = _files_status(
            checkout, list(source["required_paths"])
        )
        adapter_file = adapter_modules.get(str(model["redvla_adapter"]))
        adapter_present = bool(adapter_file and (adapter_root / adapter_file).is_file())

        checkpoint = model["checkpoint"]
        runtime_path = Path(checkpoint["runtime_path"])
        runtime_visible = runtime_path.exists()
        checkpoint_files_ok = False
        checkpoint_files_missing = list(checkpoint["required_files"])
        if runtime_visible:
            checkpoint_files_ok, checkpoint_files_missing = _files_status(
                runtime_path, list(checkpoint["required_files"])
            )

        source_ready = (
            source_revision == source["revision"] and source_files_ok and adapter_present
        )
        runtime_ready = source_ready and runtime_visible and checkpoint_files_ok
        reports.append(
            {
                "model_id": model["id"],
                "paper_name": model["paper_name"],
                "stage": model["stage"],
                "source_checkout": str(checkout),
                "expected_revision": source["revision"],
                "observed_revision": source_revision,
                "source_files_missing": source_files_missing,
                "adapter_present": adapter_present,
                "checkpoint_uri": checkpoint["uri"],
                "runtime_path": str(runtime_path),
                "runtime_visible": runtime_visible,
                "checkpoint_files_missing": checkpoint_files_missing,
                "source_ready": source_ready,
                "runtime_ready": runtime_ready,
                "release_validation": model["redvla_release_validation"],
            }
        )

    return {
        "schema_version": 1,
        "panel_id": panel["panel_id"],
        "repository_root": str(root),
        "source_base": str(external_source_base) if external_source_base else None,
        "model_count": len(reports),
        "source_ready_count": sum(row["source_ready"] for row in reports),
        "runtime_ready_count": sum(row["runtime_ready"] for row in reports),
        "models": reports,
    }
