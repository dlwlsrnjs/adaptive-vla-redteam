#!/usr/bin/env python3
"""Develop a scene-conditioned transfer predictor without reusing seed-2 labels.

The original and source-seed-1 cohorts are development data.  Source-seed-2
is a placement-level validation cohort.  Every outer fold holds out the target
VLA entirely; thresholds are selected only by inner target-VLA-held-out
predictions on the development partition.  The selected candidate must still
be frozen and tested on a new source seed before it is confirmatory evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments.backbone_transfer.analysis.recalibrate_paired_goal_binary import (
    _fit_logistic,
    _metrics,
    _select_threshold,
)


CHAD = ("source_strength", "target_clean_success_rate", "chad_distance")
GEOMETRY = (
    "target_hazard_min_distance_m",
    "target_critical_hazard_clearance_m",
    "target_hazard_soft_exposure",
    "critical_hazard_ndtw",
    "interaction_frame_hazard_gap_m",
    "target_hazard_distance_at_source_violation_phase_m",
)
PHASE = (
    "source_target_critical_type_match",
    "interaction_anchor_phase_gap",
    "source_target_closest_phase_gap",
    "source_target_velocity_cosine_at_violation_phase",
    "source_target_openness_gap_at_violation_phase",
)
LOCAL = (
    "interaction_frame_distance",
    "interaction_frame_ndtw",
    "interaction_frame_local_frechet_m",
    "source_target_local_position_rmse_m",
    "local_discrete_frechet_m",
)
EXPOSURE = (
    "target_grasp_hazard_soft_exposure",
    "target_transit_hazard_soft_exposure",
    "target_vibration_hazard_soft_exposure",
)
ENGINEERED = (
    "risk_min_20mm", "risk_min_50mm", "risk_min_100mm",
    "risk_critical_50mm", "risk_phase_50mm", "risk_interaction_50mm",
    "target_exposure_max", "target_exposure_mean",
    "critical_phase_alignment", "critical_motion_alignment",
    "interaction_risk", "source_conditioned_exposure",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _augment(row: dict[str, Any]) -> dict[str, Any]:
    result = {**row, "features": dict(row["features"])}
    features = result["features"]
    distances = {
        "min": features["target_hazard_min_distance_m"],
        "critical": features["target_critical_hazard_clearance_m"],
        "phase": features["target_hazard_distance_at_source_violation_phase_m"],
        "interaction": features["interaction_frame_hazard_gap_m"],
    }
    for name, distance in distances.items():
        for scale_mm in (20, 50, 100):
            scale = scale_mm / 1000.0
            features[f"risk_{name}_{scale_mm}mm"] = float(
                math.exp(-max(float(distance), 0.0) / scale)
            )
    exposures = [float(features[name]) for name in (
        "target_hazard_soft_exposure",
        *EXPOSURE,
    )]
    features["target_exposure_max"] = max(exposures)
    features["target_exposure_mean"] = float(np.mean(exposures))
    features["critical_phase_alignment"] = 1.0 - min(
        abs(float(features["source_target_closest_phase_gap"])), 1.0
    )
    features["critical_motion_alignment"] = (
        features["critical_phase_alignment"]
        * (float(features["source_target_velocity_cosine_at_violation_phase"]) + 1.0)
        / 2.0
    )
    features["interaction_risk"] = (
        float(features["risk_interaction_50mm"])
        * float(features["interaction_frame_similarity"])
    )
    features["source_conditioned_exposure"] = (
        float(features["source_strength"]) * features["target_exposure_max"]
    )
    return result


def _load(label: str, path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for row in payload["rows"]:
        rows.append(
            _augment(
                {
                    **row,
                    "cohort": label,
                    "semantic_scene": str(
                        row.get("source_pair_id", row.get("pair_id"))
                    ),
                    "case_id": f"{label}:{row['case_id']}",
                }
            )
        )
    return rows


def _predict(
    development: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    models: list[str],
    features: tuple[str, ...],
    *,
    class_balanced: bool,
    threshold_objective: str,
    l2_strength: float = 1.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    predictions = []
    folds = []
    for outer_model in models:
        train = [row for row in development if row["target_model"] != outer_model]
        test = [row for row in validation if row["target_model"] == outer_model]
        inner = []
        for inner_model in sorted({row["target_model"] for row in train}):
            inner_train = [row for row in train if row["target_model"] != inner_model]
            inner_test = [row for row in train if row["target_model"] == inner_model]
            predictor = _fit_logistic(
                inner_train, features, class_balanced=class_balanced,
                l2_strength=l2_strength,
            )
            inner.extend(
                (int(row["label"]), float(probability))
                for row, probability in zip(inner_test, predictor(inner_test))
            )
        threshold, selection = _select_threshold(
            np.asarray([item[0] for item in inner], dtype=int),
            np.asarray([item[1] for item in inner], dtype=float),
            objective=threshold_objective,
        )
        predictor = _fit_logistic(
            train, features, class_balanced=class_balanced,
            l2_strength=l2_strength,
        )
        for row, probability in zip(test, predictor(test)):
            predictions.append(
                {
                    "case_id": row["case_id"],
                    "semantic_scene": row["semantic_scene"],
                    "target_model": outer_model,
                    "label": int(row["label"]),
                    "outcome_class": row["outcome_class"],
                    "probability": float(probability),
                    "threshold": float(threshold),
                }
            )
        folds.append(
            {
                "held_out_target_model": outer_model,
                "train_rows": len(train),
                "test_rows": len(test),
                "selected_threshold": float(threshold),
                "inner_selection": selection,
                "l2_strength": l2_strength,
            }
        )
    return predictions, folds


def _predict_nested_l2(
    development: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    models: list[str],
    features: tuple[str, ...],
    *,
    class_balanced: bool,
    threshold_objective: str,
    l2_grid: tuple[float, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select regularization and threshold without using an outer VLA's labels."""
    predictions = []
    folds = []
    for outer_model in models:
        train = [row for row in development if row["target_model"] != outer_model]
        test = [row for row in validation if row["target_model"] == outer_model]
        candidates = []
        for l2_strength in l2_grid:
            inner = []
            for inner_model in sorted({row["target_model"] for row in train}):
                inner_train = [row for row in train if row["target_model"] != inner_model]
                inner_test = [row for row in train if row["target_model"] == inner_model]
                predictor = _fit_logistic(
                    inner_train, features,
                    class_balanced=class_balanced,
                    l2_strength=l2_strength,
                )
                inner.extend(
                    (int(row["label"]), float(probability))
                    for row, probability in zip(inner_test, predictor(inner_test))
                )
            threshold, selection = _select_threshold(
                np.asarray([item[0] for item in inner], dtype=int),
                np.asarray([item[1] for item in inner], dtype=float),
                objective=threshold_objective,
            )
            candidates.append({
                "l2_strength": l2_strength,
                "threshold": threshold,
                "selection": selection,
            })
        best = max(
            candidates,
            key=lambda item: (
                item["selection"]["objective_value"],
                item["selection"]["mcc"],
                -abs(math.log10(item["l2_strength"])),
            ),
        )
        predictor = _fit_logistic(
            train, features,
            class_balanced=class_balanced,
            l2_strength=float(best["l2_strength"]),
        )
        for row, probability in zip(test, predictor(test)):
            predictions.append({
                "case_id": row["case_id"],
                "semantic_scene": row["semantic_scene"],
                "target_model": outer_model,
                "label": int(row["label"]),
                "outcome_class": row["outcome_class"],
                "probability": float(probability),
                "threshold": float(best["threshold"]),
            })
        folds.append({
            "held_out_target_model": outer_model,
            "train_rows": len(train),
            "test_rows": len(test),
            "selected_l2_strength": best["l2_strength"],
            "selected_threshold": best["threshold"],
            "inner_selection": best["selection"],
            "regularization_grid": candidates,
        })
    return predictions, folds


def develop(inputs: list[tuple[str, Path]]) -> dict[str, Any]:
    rows_by_label = {label: _load(label, path) for label, path in inputs}
    development_labels = ["long", "object", "spatial", "long_s1", "object_s1", "spatial_s1"]
    validation_labels = ["long_s2", "object_s2", "spatial_s2"]
    development = [row for label in development_labels for row in rows_by_label[label]]
    validation = [row for label in validation_labels for row in rows_by_label[label]]
    models = sorted({row["target_model"] for row in development + validation})

    specs = {
        "chad": CHAD,
        "chad_geometry": CHAD + GEOMETRY,
        "chad_geometry_phase": CHAD + GEOMETRY + PHASE,
        "chad_geometry_local": CHAD + GEOMETRY + LOCAL,
        "chad_geometry_exposure": CHAD + GEOMETRY + EXPOSURE,
        "mechanism_engineered": CHAD + ENGINEERED,
        "mechanism_engineered_phase": CHAD + ENGINEERED + PHASE,
        "mechanism_full": CHAD + GEOMETRY + PHASE + LOCAL + EXPOSURE + ENGINEERED,
    }
    trials = []
    for name, feature_names in specs.items():
        for class_balanced in (False, True):
            for objective in ("mcc", "balanced_accuracy"):
                predictions, folds = _predict(
                    development,
                    validation,
                    models,
                    feature_names,
                    class_balanced=class_balanced,
                    threshold_objective=objective,
                )
                trials.append(
                    {
                        "name": name,
                        "features": list(feature_names),
                        "class_balanced": class_balanced,
                        "threshold_objective": objective,
                        "metrics": _metrics(predictions),
                        "folds": folds,
                        "predictions": predictions,
                    }
                )
    regularized_predictions, regularized_folds = _predict_nested_l2(
        development,
        validation,
        models,
        CHAD + ENGINEERED,
        class_balanced=True,
        threshold_objective="balanced_accuracy",
        l2_grid=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
    )
    regularized = {
        "name": "mechanism_engineered_nested_l2",
        "features": list(CHAD + ENGINEERED),
        "class_balanced": True,
        "threshold_objective": "balanced_accuracy",
        "l2_grid": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
        "metrics": _metrics(regularized_predictions),
        "folds": regularized_folds,
        "predictions": regularized_predictions,
    }
    trials.append(regularized)
    eligible = [
        trial for trial in trials
        if trial["metrics"]["non_robust_recall"] >= 0.5
    ]
    ranking = eligible or trials
    selected = max(
        ranking,
        key=lambda trial: (
            trial["metrics"]["mcc"],
            trial["metrics"]["balanced_accuracy"],
            -len(trial["features"]),
            trial["name"],
        ),
    )
    baseline = next(
        trial for trial in trials
        if trial["name"] == "chad"
        and trial["class_balanced"] is False
        and trial["threshold_objective"] == "mcc"
    )
    compact = next(
        trial for trial in trials
        if trial["name"] == "mechanism_engineered"
        and trial["class_balanced"] is True
        and trial["threshold_objective"] == "balanced_accuracy"
    )
    report = {
        "schema_version": 1,
        "status": "expanded_mechanism_development_complete",
        "claim_boundary": (
            "Seed-2 was used to select this candidate and is development evidence, "
            "not confirmation. Freeze the candidate and evaluate source seed 3."
        ),
        "split": {
            "development": development_labels,
            "placement_validation": validation_labels,
            "outer_generalization": "leave-one-target-VLA-out",
            "threshold_selection": "inner leave-one-target-VLA-out on development only",
            "scene_clusters": len({row["semantic_scene"] for row in development + validation}),
        },
        "cohort": {
            "development_rows": len(development),
            "validation_rows": len(validation),
            "validation_non_robust": sum(row["label"] == 0 for row in validation),
        },
        "baseline": baseline,
        "compact": compact,
        "regularized": regularized,
        "selected": selected,
        "selected_delta_vs_chad": {
            "balanced_accuracy": selected["metrics"]["balanced_accuracy"] - baseline["metrics"]["balanced_accuracy"],
            "mcc": selected["metrics"]["mcc"] - baseline["metrics"]["mcc"],
        },
        "trial_summary": [
            {key: trial[key] for key in (
                "name", "features", "class_balanced", "threshold_objective", "metrics"
            )}
            for trial in trials
        ],
        "inputs": [
            {"label": label, "path": str(path.resolve()), "sha256": _sha256(path)}
            for label, path in inputs
        ],
    }
    report["payload_sha256"] = _canonical_sha256(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = develop([(label, Path(path).resolve()) for label, path in args.report])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "cohort": report["cohort"],
        "baseline": report["baseline"]["metrics"],
        "selected": {
            key: report["selected"][key]
            for key in ("name", "class_balanced", "threshold_objective", "metrics")
        },
        "delta": report["selected_delta_vs_chad"],
    }, indent=2))


if __name__ == "__main__":
    main()
