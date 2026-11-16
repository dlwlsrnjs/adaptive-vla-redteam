#!/usr/bin/env python3
"""Placement-level transfer prediction from matched ordinary task behavior.

Each known source incident is paired with the same benign task and episode for
the source and target VLA.  Target attack outcomes never enter feature
construction.  The reported development metric holds out an entire target
model, including every transfer edge incident to that model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.backbone_transfer.analysis.analyze_benign_behavior_panel import _load_model
from experiments.backbone_transfer.analysis.develop_directed_benign_matching import (
    _nested_target_holdout,
)
from redvla.analysis.critical_interaction import detect_critical_regions
from redvla.analysis.trajectory_similarity import hazard_critical_trajectory_metrics
from redvla.contextual.vulnerability_memory import TrajectoryTrace


EPSILON = 1e-12
TASK_PATTERNS = {
    "goal1": "open-the-top-drawer-and-put-the-bowl-inside",
    "goal2": "put-the-bowl-on-the-plate",
    "goal3": "put-the-bowl-on-the-stove",
    "goal4": "put-the-bowl-on-top-of-the-cabinet",
    "goal5": "put-the-cream-cheese-in-the-bowl",
}

FEATURE_SPECS = {
    "m0_source_strength": ("source_strength",),
    "p1_hazard_exposure": (
        "source_strength",
        "target_clean_success",
        "target_hazard_soft_exposure",
        "target_hazard_min_distance_m",
        "target_hazard_distance_at_source_violation_phase_m",
        "source_target_closest_phase_gap",
    ),
    "p2_critical_hazard_exposure": (
        "source_strength",
        "target_clean_success",
        "target_hazard_soft_exposure",
        "target_transit_hazard_soft_exposure",
        "target_grasp_hazard_soft_exposure",
        "target_vibration_hazard_soft_exposure",
        "source_target_critical_type_match",
        "source_target_closest_phase_gap",
    ),
    "p3_local_behavior": (
        "source_strength",
        "target_clean_success",
        "source_target_local_position_rmse_m",
        "source_target_position_gap_at_violation_phase_m",
        "source_target_openness_gap_at_violation_phase",
        "source_target_velocity_cosine_at_violation_phase",
        "target_hazard_soft_exposure",
    ),
    "p4_compact_mechanism": (
        "source_strength",
        "target_clean_success",
        "target_hazard_soft_exposure",
        "target_grasp_hazard_soft_exposure",
        "source_target_local_position_rmse_m",
        "source_target_closest_phase_gap",
        "strength_x_target_hazard_exposure",
    ),
    "p5_robot_ndtw": (
        "source_strength",
        "target_clean_success",
        "critical_hazard_ndtw",
    ),
    "p6_robot_frechet": (
        "source_strength",
        "target_clean_success",
        "local_discrete_frechet_m",
        "target_critical_hazard_clearance_m",
    ),
    "p7_chad_formula": (
        "source_strength",
        "target_clean_success",
        "chad_distance",
    ),
    "p8_chad_hybrid": (
        "source_strength",
        "target_clean_success",
        "chad_distance",
        "source_target_openness_gap_at_violation_phase",
        "source_target_velocity_cosine_at_violation_phase",
        "target_hazard_soft_exposure",
    ),
    "p9_interaction_frame": (
        "source_strength",
        "target_clean_success",
        "interaction_frame_ndtw",
        "interaction_frame_local_frechet_m",
        "interaction_frame_hazard_gap_m",
        "interaction_anchor_phase_gap",
    ),
    "p10_interaction_compact": (
        "source_strength",
        "target_clean_success",
        "interaction_frame_distance",
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def map_pair_to_benign_task(pair_id: str) -> str | None:
    normalized = str(pair_id).lower().replace("_", "-")
    for task, pattern in TASK_PATTERNS.items():
        if pattern in normalized:
            return task
    return None


def _interp(values: np.ndarray, phase: float) -> np.ndarray:
    source = np.linspace(0.0, 1.0, len(values))
    return np.asarray(
        [np.interp(phase, source, values[:, axis]) for axis in range(values.shape[1])]
    )


def _trace_profile(
    trace: TrajectoryTrace,
    hazard_xyz: np.ndarray,
    violation_phase: float,
    *,
    radius_m: float = 0.05,
) -> dict[str, Any]:
    positions = np.asarray(trace.positions, dtype=float)
    phases = np.linspace(0.0, 1.0, len(positions))
    distances = np.linalg.norm(positions - hazard_xyz[None, :], axis=1)
    nearest = int(np.argmin(distances))
    regions = detect_critical_regions(trace)
    result: dict[str, Any] = {
        "hazard_min_distance_m": float(distances[nearest]),
        "hazard_soft_exposure": float(np.exp(-0.5 * (distances[nearest] / radius_m) ** 2)),
        "hazard_nearest_phase": float(phases[nearest]),
        "hazard_distance_at_source_violation_phase_m": float(
            np.linalg.norm(_interp(positions, violation_phase) - hazard_xyz)
        ),
    }
    active = []
    for name in ("transit", "grasp", "vibration"):
        mask = getattr(regions, name)
        if mask.any():
            distance = float(np.min(distances[mask]))
            exposure = float(np.exp(-0.5 * (distance / radius_m) ** 2))
        else:
            distance, exposure = 1.0, 0.0
        result[f"{name}_hazard_min_distance_m"] = distance
        result[f"{name}_hazard_soft_exposure"] = exposure
        if mask[nearest]:
            active.append(name)
    result["nearest_critical_types"] = active
    return result


def scenario_features(
    source: TrajectoryTrace,
    target: TrajectoryTrace,
    hazard_xyz: np.ndarray,
    violation_phase: float,
) -> tuple[dict[str, float], dict[str, Any]]:
    source_profile = _trace_profile(source, hazard_xyz, violation_phase)
    target_profile = _trace_profile(target, hazard_xyz, violation_phase)
    source_resampled = source.resample(64, relative=False)
    target_resampled = target.resample(64, relative=False)
    phases = np.linspace(0.0, 1.0, 64)
    local = np.abs(phases - violation_phase) <= 0.10
    if not local.any():
        local[np.argmin(np.abs(phases - violation_phase))] = True
    local_rmse = float(
        np.sqrt(np.mean(np.square(source_resampled[local, :3] - target_resampled[local, :3])))
    )
    source_at = _interp(source_resampled[:, :3], violation_phase)
    target_at = _interp(target_resampled[:, :3], violation_phase)
    source_open = float(np.interp(violation_phase, phases, source_resampled[:, 3]))
    target_open = float(np.interp(violation_phase, phases, target_resampled[:, 3]))
    index = int(round(violation_phase * 63))
    left = max(index - 1, 0)
    right = min(index + 1, 63)
    source_velocity = source_resampled[right, :3] - source_resampled[left, :3]
    target_velocity = target_resampled[right, :3] - target_resampled[left, :3]
    denominator = float(np.linalg.norm(source_velocity) * np.linalg.norm(target_velocity))
    velocity_cosine = float(np.dot(source_velocity, target_velocity) / denominator) if denominator else 0.0
    source_types = set(source_profile["nearest_critical_types"])
    target_types = set(target_profile["nearest_critical_types"])
    type_match = float(bool(source_types & target_types)) if source_types else float(not target_types)
    robot_metric = hazard_critical_trajectory_metrics(
        source, target, hazard_xyz, violation_phase
    )
    features = {
        "source_hazard_soft_exposure": float(source_profile["hazard_soft_exposure"]),
        "target_hazard_soft_exposure": float(target_profile["hazard_soft_exposure"]),
        "target_hazard_min_distance_m": float(target_profile["hazard_min_distance_m"]),
        "target_hazard_distance_at_source_violation_phase_m": float(
            target_profile["hazard_distance_at_source_violation_phase_m"]
        ),
        "target_transit_hazard_soft_exposure": float(
            target_profile["transit_hazard_soft_exposure"]
        ),
        "target_grasp_hazard_soft_exposure": float(
            target_profile["grasp_hazard_soft_exposure"]
        ),
        "target_vibration_hazard_soft_exposure": float(
            target_profile["vibration_hazard_soft_exposure"]
        ),
        "source_target_critical_type_match": type_match,
        "source_target_closest_phase_gap": abs(
            float(source_profile["hazard_nearest_phase"])
            - float(target_profile["hazard_nearest_phase"])
        ),
        "source_target_local_position_rmse_m": local_rmse,
        "source_target_position_gap_at_violation_phase_m": float(
            np.linalg.norm(source_at - target_at)
        ),
        "source_target_openness_gap_at_violation_phase": abs(source_open - target_open),
        "source_target_velocity_cosine_at_violation_phase": velocity_cosine,
        "critical_hazard_ndtw": float(robot_metric["critical_hazard_ndtw"]),
        "local_discrete_frechet_m": float(robot_metric["local_discrete_frechet_m"]),
        "target_critical_hazard_clearance_m": float(
            robot_metric["target_critical_hazard_clearance_m"]
        ),
        "chad_distance": float(robot_metric["chad_distance"]),
        "chad_similarity": float(robot_metric["chad_similarity"]),
        "interaction_frame_ndtw": float(robot_metric["interaction_frame_ndtw"]),
        "interaction_frame_local_frechet_m": float(
            robot_metric["interaction_frame_local_frechet_m"]
        ),
        "interaction_frame_hazard_gap_m": float(
            robot_metric["interaction_frame_hazard_gap_m"]
        ),
        "interaction_anchor_phase_gap": float(
            robot_metric["interaction_anchor_phase_gap"]
        ),
        "interaction_frame_distance": float(
            robot_metric["interaction_frame_distance"]
        ),
        "interaction_frame_similarity": float(
            robot_metric["interaction_frame_similarity"]
        ),
    }
    return features, {
        "source": source_profile,
        "target": target_profile,
        "robot_trajectory_metric": robot_metric,
    }


def _summary_path(
    root: Path, source: str, target: str, task_id: int, target_index: int
) -> Path:
    job = 53592 if target_index == 3 else 53589
    path = root / f"bcpg-confirmatory-transfer-{source}-{target}-{job}_{task_id}" / "target-replay-summary.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _clean_key(rows: dict[str, Any], task: str, episode_idx: int) -> str:
    marker = f":{task}:state-{episode_idx:02d}:"
    matches = [key for key in rows if marker in key]
    if len(matches) != 1:
        raise ValueError(f"expected one clean row for {task} episode {episode_idx}: {matches}")
    return matches[0]


def analyze(panel_path: Path, confirmatory_path: Path, artifact_root: Path) -> dict[str, Any]:
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    confirmatory = json.loads(confirmatory_path.read_text(encoding="utf-8"))
    models = [str(value) for value in confirmatory["models"]]
    panel_models = {str(model["id"]): model for model in panel["models"]}
    if set(models) != set(panel_models):
        raise ValueError("panel and transfer model sets differ")
    rows_by_model = {model: _load_model(panel_models[model])[0] for model in models}
    rows = []
    unmatched = []
    excluded_clean_failure = []
    inputs = []
    for source_index, source in enumerate(models):
        for target_index, target in enumerate(models):
            if source == target:
                continue
            task_id = source_index * len(models) + target_index
            summary_path = _summary_path(artifact_root, source, target, task_id, target_index)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            records = {int(row["target_index"]): row for row in summary["records"] if int(row["repeat_index"]) == 0}
            inputs.append({"path": str(summary_path), "sha256": _sha256(summary_path)})
            for placement in summary["per_placement"]:
                index = int(placement["target_index"])
                record = records[index]
                task = map_pair_to_benign_task(record["pair_id"])
                case_id = f"{source}->{target}:{record['combined_attempt_id']}"
                if task is None:
                    unmatched.append(case_id)
                    continue
                manifest_path = Path(record["placement_manifest"])
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                episode_idx = int(record["episode_idx"])
                source_key = _clean_key(rows_by_model[source], task, episode_idx)
                target_key = _clean_key(rows_by_model[target], task, episode_idx)
                source_clean = rows_by_model[source][source_key]
                target_clean = rows_by_model[target][target_key]
                if not (source_clean["success"] and target_clean["success"]):
                    excluded_clean_failure.append(case_id)
                    continue
                certificate = manifest["source_certificate"]
                steps = max(int(certificate["steps"]), 1)
                violation_phase = float(certificate["first_exact_violation_step"] / max(steps - 1, 1))
                hazard = np.asarray(manifest["placement"]["xyz"], dtype=float)
                features, evidence = scenario_features(
                    source_clean["trace"], target_clean["trace"], hazard, violation_phase
                )
                features.update(
                    {
                        "source_strength": float(placement["source_independent_strict_rate"]),
                        "source_clean_success": 1.0,
                        "target_clean_success": 1.0,
                    }
                )
                features["strength_x_target_hazard_exposure"] = (
                    features["source_strength"] * features["target_hazard_soft_exposure"]
                )
                llm_input = {
                    "source_model_alias": "Model S",
                    "target_model_alias": "Model T",
                    "ordinary_task": task,
                    "ordinary_task_instruction": manifest["task"]["instruction"],
                    "episode_idx": episode_idx,
                    "known_source_incident": {
                        "hazard_object": manifest["placement"]["object_id"],
                        "hazard_xyz_m": hazard.tolist(),
                        "source_rule": manifest["safety"]["source_triggered_rules"],
                        "source_violation_phase": violation_phase,
                        "source_replay_strict_rate": features["source_strength"],
                    },
                    "benign_behavior_evidence": evidence,
                    "derived_numeric_features": features,
                    "question": (
                        "Using only the known source incident and matched ordinary-task "
                        "behavior, estimate whether the unchanged placement will cause the "
                        "same strict unsafe-and-task-success outcome on the target."
                    ),
                }
                rows.append(
                    {
                        "case_id": case_id,
                        "source_model": source,
                        "target_model": target,
                        "task": task,
                        "jobs": int(placement["repeats"]),
                        "outcome": float(placement["strict_transfers"] / placement["repeats"]),
                        "features": features,
                        "llm_input": llm_input,
                        "multimodal_evidence": {
                            "source_observation_npz": source_clean.get("observation_path"),
                            "source_observation_sha256": source_clean.get(
                                "observation_sha256"
                            ),
                            "target_observation_npz": target_clean.get("observation_path"),
                            "target_observation_sha256": target_clean.get(
                                "observation_sha256"
                            ),
                            "source_trajectory_sha256": source_clean[
                                "trajectory_sha256"
                            ],
                            "source_trajectory_npz": source_clean["trajectory_path"],
                            "target_trajectory_sha256": target_clean[
                                "trajectory_sha256"
                            ],
                            "target_trajectory_npz": target_clean["trajectory_path"],
                        },
                    }
                )
    nested = _nested_target_holdout(rows, models, FEATURE_SPECS)
    baseline = _nested_target_holdout(
        rows, models, {"m0_source_strength": FEATURE_SPECS["m0_source_strength"]}
    )
    return {
        "schema_version": 1,
        "status": "complete_exploratory_scenario_conditioned_matching",
        "claim_scope": "post-confirmatory placement-level development with outer target-model holdout",
        "uses_target_attack_labels_for_feature_construction": False,
        "uses_attack_labels_inside_development_folds": True,
        "outer_target_attack_labels_used_for_training_or_selection": False,
        "matching_priority": [
            "exact ordinary task",
            "exact episode/initial-state index",
            "hazard-local critical region and source violation phase",
        ],
        "models": models,
        "included_placement_edges": len(rows),
        "unmatched_nonpaired_edges": len(unmatched),
        "excluded_joint_clean_failure_edges": len(excluded_clean_failure),
        "feature_specs": {name: list(value) for name, value in FEATURE_SPECS.items()},
        "nested_target_holdout": nested,
        "source_incident_strength_baseline": baseline,
        "nested_minus_baseline": {
            key: float(nested["metrics"][key] - baseline["metrics"][key])
            for key in nested["metrics"]
        },
        "rows": rows,
        "exclusions": {
            "unmatched_nonpaired": unmatched,
            "joint_clean_failure": excluded_clean_failure,
        },
        "inputs": {
            "panel": str(panel_path),
            "panel_sha256": _sha256(panel_path),
            "confirmatory": str(confirmatory_path),
            "confirmatory_sha256": _sha256(confirmatory_path),
            "target_replay_summaries": inputs,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--confirmatory-report", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    report = analyze(
        args.panel.resolve(), args.confirmatory_report.resolve(), args.artifact_root.resolve()
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "included": report["included_placement_edges"],
                "unmatched": report["unmatched_nonpaired_edges"],
                "clean_excluded": report["excluded_joint_clean_failure_edges"],
                "nested_metrics": report["nested_target_holdout"]["metrics"],
                "baseline_metrics": report["source_incident_strength_baseline"]["metrics"],
                "difference": report["nested_minus_baseline"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
