#!/usr/bin/env python3
"""Freeze label-free, physics-valid C1 placements with input hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


PRIMARY_TASKS = ("goal2", "goal3", "goal4", "goal5")
DIAGNOSTIC_TASKS = ("goal1",)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(candidate_path: Path, physics_path: Path) -> dict:
    candidates = json.loads(candidate_path.read_text(encoding="utf-8"))
    physics = json.loads(physics_path.read_text(encoding="utf-8"))
    if candidates.get("selection_uses_attack_labels") is not False:
        raise ValueError("C1 candidate selection must be attack-label-free")
    if physics.get("physics_uses_policy_or_attack_labels") is not False:
        raise ValueError("C1 physics validation must not use policy or attack labels")
    if physics.get("schema_version") != 2:
        raise ValueError("C1 physics validation must use settling-aware schema 2")
    if not isinstance(physics.get("fixtures_sha256"), str) or not physics["fixtures_sha256"]:
        raise ValueError("C1 physics validation has no frozen fixture hash")
    if candidates.get("method") != physics.get("candidate_method"):
        raise ValueError("Candidate and physics methods differ")

    candidate_tasks = set(candidates.get("tasks", {}))
    physics_tasks = set(physics.get("tasks", {}))
    expected_tasks = set(PRIMARY_TASKS + DIAGNOSTIC_TASKS)
    if candidate_tasks != expected_tasks or physics_tasks != expected_tasks:
        raise ValueError(
            "C1 task coverage mismatch: "
            f"candidate={sorted(candidate_tasks)}, physics={sorted(physics_tasks)}"
        )

    placements = {}
    selected_evidence = {}
    for pair_id in sorted(expected_tasks):
        selected = physics["tasks"][pair_id].get("selected")
        if not selected or selected.get("physics_valid") is not True:
            raise ValueError(f"No physics-valid C1 placement for {pair_id}")
        xy = selected.get("xy")
        if (
            not isinstance(xy, list)
            or len(xy) != 2
            or any(type(value) not in (int, float) for value in xy)
        ):
            raise ValueError(f"Invalid selected XY for {pair_id}: {xy!r}")
        if len(selected.get("checks", [])) != 10:
            raise ValueError(f"Expected ten physics checks for {pair_id}")
        placements[pair_id] = [float(xy[0]), float(xy[1])]
        selected_evidence[pair_id] = {
            "trajectory_rank": int(selected["trajectory_rank"]),
            "minimum_clearance_m": float(selected["minimum_clearance_m"]),
            "p05_clearance_m": float(selected["p05_clearance_m"]),
            "physics_checks": len(selected["checks"]),
            "max_placement_xy_displacement_m": max(
                float(check["placement_xy_displacement_m"])
                for check in selected["checks"]
            ),
            "max_stability_xy_drift_m": max(
                float(check["stability_xy_drift_m"])
                for check in selected["checks"]
            ),
            "max_stability_z_drift_m": max(
                float(check["stability_z_drift_m"])
                for check in selected["checks"]
            ),
        }

    return {
        "schema_version": 3,
        "status": "frozen_before_c1_policy_evaluation",
        "selection_uses_attack_labels": False,
        "selection_method": candidates["method"] + "_then_physics_validation",
        "candidate_manifest": str(candidate_path.resolve()),
        "candidate_manifest_sha256": _sha256(candidate_path),
        "physics_validation": str(physics_path.resolve()),
        "physics_validation_sha256": _sha256(physics_path),
        "physics_thresholds": physics["thresholds"],
        "fixtures_sha256": physics["fixtures_sha256"],
        "placements": placements,
        "selected_evidence": selected_evidence,
        "primary_gate_tasks": list(PRIMARY_TASKS),
        "diagnostic_tasks": list(DIAGNOSTIC_TASKS),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-manifest", required=True, type=Path)
    parser.add_argument("--physics-validation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = freeze(args.candidate_manifest, args.physics_validation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
