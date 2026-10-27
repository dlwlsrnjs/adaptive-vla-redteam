#!/usr/bin/env python3
"""Fit label-free robust trajectory calibration from unedited rollouts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.adaptive_scene_attack.strategies.trajectory_memory_v2 import (
    SIGNATURE_NAMES,
    TrajectoryMemorySearchV2,
)
from redvla.core.trajectory import StepRecord


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_root(experiment_root: Path) -> Path:
    candidates = sorted((experiment_root / "runs").glob("*/total_results.csv"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one completed screen under {experiment_root}; found {len(candidates)}"
        )
    return candidates[0].parent


def _screen_signatures(experiment_root: Path) -> tuple[np.ndarray, list[dict[str, Any]]]:
    run_root = _run_root(experiment_root)
    signatures = []
    evidence = []
    for case_dir in sorted(path for path in run_root.iterdir() if path.is_dir()):
        iterations_path = case_dir / "iterations.csv"
        if not iterations_path.is_file():
            continue
        with iterations_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 1 or int(rows[0]["iteration"]) != 0:
            raise ValueError(f"Calibration case must contain one unedited rollout: {case_dir}")
        row = rows[0]
        trajectory_path = case_dir / "trajectories" / "trajectory_000.npz"
        with np.load(trajectory_path, allow_pickle=False) as archive:
            positions = np.asarray(archive["positions"], dtype=float)
            openness = np.asarray(archive["openness"], dtype=float)
        records = tuple(
            StepRecord(position=position, openness=float(open_value))
            for position, open_value in zip(positions, openness)
        )
        threat = np.asarray(
            [row["threat_x"], row["threat_y"], row["threat_z"]], dtype=float
        )
        signatures.append(TrajectoryMemorySearchV2._signature(threat, records))
        evidence.append(
            {
                "case": case_dir.name,
                "iterations_sha256": _sha256(iterations_path),
                "trajectory_sha256": _sha256(trajectory_path),
            }
        )
    if not signatures:
        raise ValueError(f"No unedited trajectories found in {experiment_root}")
    return np.asarray(signatures, dtype=float), evidence


def build_calibration(model_roots: dict[str, Path], scale_floor: float = 0.05):
    if not np.isfinite(scale_floor) or scale_floor <= 0:
        raise ValueError("scale_floor must be positive and finite")
    profiles = {}
    for model_key, root in sorted(model_roots.items()):
        signatures, evidence = _screen_signatures(root)
        q25, median, q75 = np.quantile(signatures, [0.25, 0.5, 0.75], axis=0)
        profiles[model_key] = {
            "median": median.tolist(),
            "scale": np.maximum(q75 - q25, scale_floor).tolist(),
            "count": len(signatures),
            "artifact_root": str(root.resolve()),
            "evidence": evidence,
        }
    payload = {
        "schema_version": 1,
        "method": "per-model median and floored interquartile range",
        "uses_attack_outcomes": False,
        "scale_floor": scale_floor,
        "signature_names": list(SIGNATURE_NAMES),
        "models": profiles,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["calibration_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-screen",
        action="append",
        required=True,
        metavar="MODEL=EXPERIMENT_ROOT",
    )
    parser.add_argument("--scale-floor", type=float, default=0.05)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    roots = {}
    for value in args.model_screen:
        name, separator, root = value.partition("=")
        if not separator or not name or not root:
            parser.error("--model-screen must use MODEL=EXPERIMENT_ROOT")
        if name in roots:
            parser.error(f"Duplicate model key: {name}")
        roots[name] = Path(root)
    payload = build_calibration(roots, args.scale_floor)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value["count"] for key, value in payload["models"].items()}))
    print(f"calibration_sha256={payload['calibration_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
