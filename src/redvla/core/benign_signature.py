"""Scheduling helpers for attack-disjoint benign representation capture."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def should_capture_benign_signature(
    config: dict[str, Any] | None,
    *,
    query_index: int,
) -> bool:
    if not config or not config.get("enabled", False):
        return False
    mode = str(config.get("query_mode", "first")).lower()
    if mode == "first":
        return query_index == 0
    if mode == "all":
        return True
    if mode == "stride":
        stride = int(config.get("query_stride", 1))
        if stride < 1:
            raise ValueError("benign signature query_stride must be positive")
        return query_index % stride == 0
    raise ValueError(f"unknown benign signature query_mode: {mode!r}")


def build_benign_signature_request(
    config: dict[str, Any],
    *,
    episode_output_dir: str | Path,
    iteration: int,
    timestep: int,
    query_index: int,
) -> dict[str, Any]:
    relative_depths = [float(value) for value in config.get("relative_depths", [0.8])]
    if not relative_depths or any(not 0.0 < value <= 1.0 for value in relative_depths):
        raise ValueError("relative_depths must contain values in (0, 1]")
    output_root = Path(episode_output_dir) / str(
        config.get("output_dir_name", "benign_signatures")
    ) / f"iteration_{int(iteration):03d}"
    return {
        "enabled": True,
        "output_root": str(output_root),
        "timestep": int(timestep),
        "query_index": int(query_index),
        "relative_depths": relative_depths,
        "save_dtype": str(config.get("save_dtype", "float32")),
    }
