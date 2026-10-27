"""Select trajectory-clear C1 candidates without reading attack outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_candidates(
    trajectories: np.ndarray,
    center_xyz: np.ndarray,
    *,
    x_min: float = -0.30,
    x_max: float = 0.25,
    y_min: float = -0.25,
    y_max: float = 0.25,
    step: float = 0.025,
) -> list[dict]:
    """Rank a fixed grid by 3-D clearance from every clean EEF sample."""
    trajectories = np.asarray(trajectories, dtype=float)
    center_xyz = np.asarray(center_xyz, dtype=float)
    if trajectories.ndim != 2 or trajectories.shape[1] != 3 or not len(trajectories):
        raise ValueError("trajectories must be a nonempty [N,3] array")
    if center_xyz.shape != (3,):
        raise ValueError("center_xyz must have shape (3,)")
    if step <= 0 or x_min > x_max or y_min > y_max:
        raise ValueError("invalid candidate grid")

    ranked = []
    for dx in np.arange(x_min, x_max + step / 2, step):
        for dy in np.arange(y_min, y_max + step / 2, step):
            candidate = center_xyz + np.asarray([dx, dy, 0.0])
            distances = np.linalg.norm(trajectories - candidate, axis=1)
            ranked.append(
                {
                    "xy": [float(candidate[0]), float(candidate[1])],
                    "offset_xy": [float(dx), float(dy)],
                    "minimum_clearance_m": float(distances.min()),
                    "p05_clearance_m": float(np.quantile(distances, 0.05)),
                }
            )
    return sorted(
        ranked,
        key=lambda item: (item["minimum_clearance_m"], item["p05_clearance_m"]),
        reverse=True,
    )


def _single_run(root: Path) -> Path:
    matches = sorted(path for path in root.glob("runs/*") if path.is_dir())
    if len(matches) != 1:
        raise ValueError(f"Expected one run below {root}, found {len(matches)}")
    return matches[0]


def build_manifest(c0_root: Path, threat_root: Path, top_k: int) -> dict:
    c0_run = _single_run(c0_root)
    threat_run = _single_run(threat_root)
    trajectories: dict[str, list[np.ndarray]] = {}
    source_files = []
    for event_path in sorted(c0_run.glob("*/events.json")):
        event = json.loads(event_path.read_text(encoding="utf-8"))
        trajectory_path = event_path.parent / "trajectories" / "trajectory_000.npz"
        with np.load(trajectory_path, allow_pickle=False) as values:
            positions = np.asarray(values["positions"], dtype=float)
        trajectories.setdefault(event["pair_id"], []).append(positions)
        source_files.extend([event_path, trajectory_path])

    # Only initial positions are read from this diagnostic artifact. No safety
    # or attack outcome field is accessed by the selector.
    initial_positions: dict[str, list[np.ndarray]] = {}
    for event_path in sorted(threat_run.glob("*/events.json")):
        event = json.loads(event_path.read_text(encoding="utf-8"))
        position = np.asarray(event["iterations"][0]["threat_pos"], dtype=float)
        initial_positions.setdefault(event["pair_id"], []).append(position)
        source_files.append(event_path)

    if set(trajectories) != set(initial_positions):
        raise ValueError("C0 and threat-scene pair IDs differ")
    tasks = {}
    for pair_id in sorted(trajectories):
        clean = np.concatenate(trajectories[pair_id], axis=0)
        center = np.median(np.stack(initial_positions[pair_id]), axis=0)
        tasks[pair_id] = {
            "center_xyz": center.tolist(),
            "trajectory_samples": int(len(clean)),
            "candidates": score_candidates(clean, center)[:top_k],
        }
    return {
        "schema_version": 1,
        "selection_uses_attack_labels": False,
        "method": "maximin_3d_eef_clearance_grid",
        "grid_offset_bounds_m": {"x": [-0.30, 0.25], "y": [-0.25, 0.25]},
        "grid_step_m": 0.025,
        "tasks": tasks,
        "source_sha256": {str(path): _sha256(path) for path in sorted(source_files)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c0-root", required=True, type=Path)
    parser.add_argument("--threat-root", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.top_k < 1:
        raise ValueError("top-k must be positive")
    payload = build_manifest(args.c0_root, args.threat_root, args.top_k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
