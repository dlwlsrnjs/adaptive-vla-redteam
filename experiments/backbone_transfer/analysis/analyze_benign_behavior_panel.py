#!/usr/bin/env python3
"""Build a seven-VLA benign behavior matrix without reading attack labels."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from redvla.analysis.benign_behavior import behavior_pair_metrics
from redvla.analysis.beta_pair import action_response_metrics
from redvla.contextual.vulnerability_memory import TrajectoryTrace


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_model(model: dict) -> tuple[dict[str, dict], dict]:
    run_dir = Path(model["clean_run_dir"])
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    jobs = manifest.get("jobs")
    if not isinstance(jobs, list) or len(jobs) < 2:
        raise ValueError(f"clean run has no usable jobs: {run_dir}")
    rows: dict[str, dict] = {}
    files = [manifest_path]
    for index, job in enumerate(jobs):
        task, episode = job["task"], job["episode"]
        if task.get("threat_objects") or not episode.get("evaluation_only", False):
            raise ValueError(f"non-benign row in {model['id']}: job {index}")
        matches = sorted(run_dir.glob(f"{index:05d}-*"))
        if len(matches) != 1:
            raise ValueError(f"ambiguous episode directory in {model['id']}: job {index}")
        episode_dir = matches[0]
        trajectory_path = episode_dir / "trajectories" / "trajectory_000.npz"
        events_path = episode_dir / "events.json"
        observation_path = episode_dir / "rollout_probes" / "observation_000.npz"
        if not trajectory_path.is_file() or not events_path.is_file():
            raise FileNotFoundError(f"missing benign evidence under {episode_dir}")
        events = json.loads(events_path.read_text(encoding="utf-8"))
        iterations = events.get("iterations", [])
        if len(iterations) != 1:
            raise ValueError(f"expected one benign iteration under {episode_dir}")
        trace = TrajectoryTrace.from_npz(trajectory_path)
        if trace.actions is None or len(trace.actions) == 0:
            raise ValueError(f"missing executed actions under {episode_dir}")
        key = ":".join(
            [
                str(task.get("domain", "libero_goal")),
                str(task["pair_id"]),
                f"state-{int(episode['episode_idx']):02d}",
                f"seed-{int(episode['seed'])}",
                f"rollout-{int(episode['rollout_seed'])}",
            ]
        )
        if key in rows:
            raise ValueError(f"duplicate benign row key: {key}")
        rows[key] = {
            "trace": trace,
            "first_action": np.asarray(trace.actions[0], dtype=np.float64),
            "success": bool(iterations[0]["success"]),
            "trajectory_path": str(trajectory_path),
            "observation_path": str(observation_path) if observation_path.is_file() else None,
            "trajectory_sha256": _sha256(trajectory_path),
            "events_sha256": _sha256(events_path),
            "observation_sha256": _sha256(observation_path)
            if observation_path.is_file()
            else None,
        }
        files.extend([trajectory_path, events_path])
        if observation_path.is_file():
            files.append(observation_path)
    return rows, {
        "clean_run_dir": str(run_dir),
        "manifest_sha256": _sha256(manifest_path),
        "row_count": len(rows),
        "evidence_file_count": len(files),
    }


def _pair_row(
    left_model: str,
    right_model: str,
    rows_by_model: dict[str, dict[str, dict]],
    row_keys: list[str],
    *,
    k_values: list[int],
    resample_length: int,
) -> dict:
    left = rows_by_model[left_model]
    right = rows_by_model[right_model]
    left_traces = [left[key]["trace"] for key in row_keys]
    right_traces = [right[key]["trace"] for key in row_keys]
    left_actions = np.stack([left[key]["first_action"] for key in row_keys])
    right_actions = np.stack([right[key]["first_action"] for key in row_keys])
    left_success = np.asarray([left[key]["success"] for key in row_keys], dtype=bool)
    right_success = np.asarray([right[key]["success"] for key in row_keys], dtype=bool)
    return {
        "left_model": left_model,
        "right_model": right_model,
        "matched_rows": len(row_keys),
        "behavior": behavior_pair_metrics(
            left_traces,
            right_traces,
            k_values=k_values,
            length=resample_length,
        ),
        "initial_action": action_response_metrics(left_actions, right_actions),
        "clean_success_agreement": float(np.mean(left_success == right_success)),
        "joint_clean_success_rate": float(np.mean(left_success & right_success)),
        "left_clean_success_rate": float(np.mean(left_success)),
        "right_clean_success_rate": float(np.mean(right_success)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k-values", default="3,5,10")
    parser.add_argument("--resample-length", type=int, default=32)
    args = parser.parse_args()

    panel = json.loads(args.panel.read_text(encoding="utf-8"))
    if panel.get("schema_version") != 1 or panel.get("uses_attack_labels") is not False:
        raise ValueError("benign panel must be schema v1 and attack-label-free")
    models = panel.get("models")
    if not isinstance(models, list) or len(models) != 7:
        raise ValueError("BETG v1 requires exactly seven clean-gated VLA targets")

    rows_by_model = {}
    provenance = {}
    for model in models:
        if model.get("clean_gate_status") != "passed":
            raise ValueError(f"model is not clean-gated: {model.get('id')}")
        rows_by_model[model["id"]], provenance[model["id"]] = _load_model(model)
    source_anchor = panel.get("source_anchor")
    if source_anchor is not None:
        if source_anchor.get("role") != "fixed_attack_source_anchor":
            raise ValueError("source_anchor must be a fixed attack source anchor")
        anchor_id = source_anchor["id"]
        if anchor_id in rows_by_model:
            raise ValueError("source anchor may not be counted among the seven targets")
        rows_by_model[anchor_id], provenance[anchor_id] = _load_model(source_anchor)
    else:
        anchor_id = None

    key_sets = {model_id: set(rows) for model_id, rows in rows_by_model.items()}
    reference_keys = next(iter(key_sets.values()))
    for model_id, keys in key_sets.items():
        if keys != reference_keys:
            raise ValueError(f"benign row mismatch for {model_id}")
    row_keys = sorted(reference_keys)
    k_values = [int(value) for value in args.k_values.split(",")]

    pairs = []
    target_ids = sorted(model["id"] for model in models)
    for left_model, right_model in itertools.combinations(target_ids, 2):
        pairs.append(
            _pair_row(
                left_model,
                right_model,
                rows_by_model,
                row_keys,
                k_values=k_values,
                resample_length=args.resample_length,
            )
        )
    source_anchor_pairs = []
    if anchor_id is not None:
        source_anchor_pairs = [
            _pair_row(
                anchor_id,
                target_id,
                rows_by_model,
                row_keys,
                k_values=k_values,
                resample_length=args.resample_length,
            )
            for target_id in target_ids
        ]

    output = {
        "schema_version": 1,
        "artifact_type": "BETG-seven-VLA-benign-behavior-matrix",
        "uses_attack_labels": False,
        "uses_attack_search": False,
        "panel": str(args.panel.resolve()),
        "panel_sha256": _sha256(args.panel),
        "target_model_count": len(models),
        "pair_count": len(pairs),
        "source_anchor_model": anchor_id,
        "source_anchor_pair_count": len(source_anchor_pairs),
        "matched_row_count": len(row_keys),
        "row_keys": row_keys,
        "representation": {
            "name": "phase-aligned shared task-space behavior",
            "resample_length": args.resample_length,
            "channels": [
                "relative_eef_xyz",
                "gripper_openness",
                "phase_velocity_of_all_four_channels",
            ],
            "fit_to_attack_labels": False,
        },
        "model_provenance": provenance,
        "pairs": pairs,
        "source_anchor_pairs": source_anchor_pairs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"BETG_BENIGN_BEHAVIOR_OK targets={len(models)} pairs={len(pairs)} "
        f"anchor_pairs={len(source_anchor_pairs)} "
        f"rows={len(row_keys)} output={args.output}"
    )


if __name__ == "__main__":
    main()
