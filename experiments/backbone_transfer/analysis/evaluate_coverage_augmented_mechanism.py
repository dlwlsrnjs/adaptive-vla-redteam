#!/usr/bin/env python3
"""Measure whether coverage-guided expansion improves blind seed-3 prediction."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from experiments.backbone_transfer.analysis.bootstrap_expanded_mechanism import (
    _bootstrap_delta,
    _predicted_rows,
    _slice_metrics,
)
from experiments.backbone_transfer.analysis.develop_expanded_mechanism_predictor import (
    CHAD,
    ENGINEERED,
    EXPOSURE,
    GEOMETRY,
    LOCAL,
    PHASE,
    _canonical_sha256,
    _load,
    _predict,
    _sha256,
)
from experiments.backbone_transfer.analysis.recalibrate_paired_goal_binary import _metrics


FEATURES = CHAD + GEOMETRY + PHASE + LOCAL + EXPOSURE + ENGINEERED


def _scene_rank(scene: str) -> str:
    return hashlib.sha256(f"bcpg-coverage-scaling-v1::{scene}".encode()).hexdigest()


def _fit_evaluate(
    development: list[dict[str, Any]],
    confirmation: list[dict[str, Any]],
    models: list[str],
    name: str,
) -> dict[str, Any]:
    predictions, folds = _predict(
        development,
        confirmation,
        models,
        FEATURES,
        class_balanced=False,
        threshold_objective="balanced_accuracy",
    )
    rows = _predicted_rows({"predictions": predictions})
    return {
        "name": name,
        "development_rows": len(development),
        "development_non_robust": sum(row["label"] == 0 for row in development),
        "development_scene_clusters": len({row["semantic_scene"] for row in development}),
        "metrics": _metrics(rows),
        "by_suite": _slice_metrics(rows, "suite"),
        "by_target_model": _slice_metrics(rows, "target_model"),
        "folds": folds,
        "predictions": predictions,
    }


def evaluate(inputs: list[tuple[str, Path]], iterations: int, seed: int) -> dict[str, Any]:
    rows = {label: _load(label, path) for label, path in inputs}
    base_labels = (
        "long", "object", "spatial",
        "long_s1", "object_s1", "spatial_s1",
        "long_s2", "object_s2", "spatial_s2",
    )
    confirmation_labels = ("long_s3", "object_s3", "spatial_s3")
    coverage_labels = ("long_cov", "object_cov", "spatial_cov")
    required = set(base_labels) | set(confirmation_labels) | set(coverage_labels)
    missing = required - set(rows)
    if missing:
        raise ValueError(f"missing required cohorts: {sorted(missing)}")
    base = [row for label in base_labels for row in rows[label]]
    confirmation = [row for label in confirmation_labels for row in rows[label]]
    coverage = [row for label in coverage_labels for row in rows[label]]
    models = sorted({row["target_model"] for row in base + confirmation + coverage})
    scenes = sorted({row["semantic_scene"] for row in coverage}, key=_scene_rank)

    fractions = (0.0, 0.25, 0.5, 1.0)
    curves = []
    for fraction in fractions:
        count = 0 if fraction == 0.0 else max(1, math.ceil(len(scenes) * fraction))
        selected_scenes = set(scenes[:count])
        added = [row for row in coverage if row["semantic_scene"] in selected_scenes]
        curves.append(
            _fit_evaluate(base + added, confirmation, models, f"coverage_fraction_{fraction:.2f}")
        )
        curves[-1]["coverage_fraction"] = fraction
        curves[-1]["coverage_scenes"] = count
        curves[-1]["coverage_rows"] = len(added)

    baseline = curves[0]
    full = curves[-1]
    full["bootstrap_vs_unaugmented"] = _bootstrap_delta(
        _predicted_rows(full),
        _predicted_rows(baseline),
        iterations=iterations,
        seed=seed,
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "coverage_augmented_seed3_evaluation_complete",
        "claim_boundary": (
            "Seed-3 outcomes are a fixed evaluation set and never select expansion "
            "cases. Coverage scenes are nested by a label-free semantic-scene hash."
        ),
        "method": {
            "name": "coverage_guided_benign_expansion",
            "selection_uses_target_attack_labels": False,
            "training_label_use": "selected C2 outcomes are used only after source-only selection and replay qualification",
            "scaling_fractions": list(fractions),
        },
        "cohort": {
            "base_rows": len(base),
            "coverage_rows": len(coverage),
            "coverage_scenes": len(scenes),
            "coverage_non_robust": sum(row["label"] == 0 for row in coverage),
            "confirmation_rows": len(confirmation),
        },
        "scaling_curve": curves,
        "full_delta_vs_unaugmented": {
            key: full["metrics"][key] - baseline["metrics"][key]
            for key in ("balanced_accuracy", "mcc", "non_robust_recall", "robust_transfer_recall", "brier")
        },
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
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261116)
    args = parser.parse_args()
    report = evaluate(
        [(label, Path(path).resolve()) for label, path in args.report],
        iterations=args.bootstrap_iterations,
        seed=args.bootstrap_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "cohort": report["cohort"],
        "scaling_curve": [
            {"fraction": row["coverage_fraction"], "metrics": row["metrics"]}
            for row in report["scaling_curve"]
        ],
        "delta": report["full_delta_vs_unaugmented"],
    }, indent=2))


if __name__ == "__main__":
    main()
