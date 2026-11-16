#!/usr/bin/env python3
"""Nested, target-VLA-held-out recalibration for paired Goal-24 prediction.

The input report already contains clean-gated paired benign features and C2
labels.  This analysis never uses the outer held-out target VLA to fit the
classifier or choose its decision threshold.  Thresholds are selected from
inner leave-one-target-VLA-out predictions made solely within the outer
training partition.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

from experiments.backbone_transfer.analysis.analyze_paired_goal_binary_prediction import (
    FEATURE_SPECS,
)


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))


def _fit_logistic(
    rows: list[dict[str, Any]],
    features: tuple[str, ...],
    *,
    class_balanced: bool,
    l2_strength: float = 1.0,
) -> Callable[[list[dict[str, Any]]], np.ndarray]:
    y = np.asarray([row["label"] for row in rows], dtype=float)
    if not len(y):
        raise ValueError("cannot fit an empty fold")
    if np.unique(y).size < 2 or not features:
        probability = float((y.sum() + 1.0) / (len(y) + 2.0))
        return lambda test: np.full(len(test), probability, dtype=float)

    x = np.asarray(
        [[row["features"][name] for name in features] for row in rows], dtype=float
    )
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    z = (x - mean) / scale
    if class_balanced:
        positive = float(y.sum())
        negative = float(len(y) - positive)
        weights = np.where(y == 1.0, len(y) / (2.0 * positive), len(y) / (2.0 * negative))
    else:
        weights = np.ones(len(y), dtype=float)

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        probability = _sigmoid(parameters[0] + z @ parameters[1:])
        loss = -float(
            np.sum(
                weights
                * (
                    y * np.log(np.clip(probability, 1e-9, 1.0))
                    + (1.0 - y) * np.log(np.clip(1.0 - probability, 1e-9, 1.0))
                )
            )
        )
        loss += 0.5 * l2_strength * float(np.square(parameters[1:]).sum())
        residual = weights * (probability - y)
        gradient = np.concatenate(
            ([float(residual.sum())], z.T @ residual + l2_strength * parameters[1:])
        )
        return loss, gradient

    initial = np.zeros(len(features) + 1, dtype=float)
    initial[0] = 0.0 if class_balanced else math.log((y.sum() + 1.0) / (len(y) - y.sum() + 1.0))
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"logistic fit failed: {fit.message}")
    parameters = np.asarray(fit.x, dtype=float)

    def predict(test: list[dict[str, Any]]) -> np.ndarray:
        test_x = np.asarray(
            [[row["features"][name] for name in features] for row in test], dtype=float
        )
        return _sigmoid(parameters[0] + ((test_x - mean) / scale) @ parameters[1:])

    return predict


def _confusion(y: np.ndarray, probability: np.ndarray, threshold: np.ndarray | float) -> dict[str, int]:
    prediction = probability >= threshold
    return {
        "tp": int(np.sum(prediction & (y == 1))),
        "tn": int(np.sum(~prediction & (y == 0))),
        "fp": int(np.sum(prediction & (y == 0))),
        "fn": int(np.sum(~prediction & (y == 1))),
    }


def _metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    y = np.asarray([row["label"] for row in predictions], dtype=int)
    probability = np.asarray([row["probability"] for row in predictions], dtype=float)
    threshold = np.asarray([row["threshold"] for row in predictions], dtype=float)
    counts = _confusion(y, probability, threshold)
    tp, tn, fp, fn = (counts[name] for name in ("tp", "tn", "fp", "fn"))
    tpr = tp / (tp + fn) if tp + fn else None
    tnr = tn / (tn + fp) if tn + fp else None
    balanced_accuracy = 0.5 * (tpr + tnr) if tpr is not None and tnr is not None else None
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "rows": len(y),
        "accuracy": float((tp + tn) / len(y)) if len(y) else None,
        "balanced_accuracy": balanced_accuracy,
        "robust_transfer_recall": tpr,
        "non_robust_recall": tnr,
        "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0,
        "brier": float(np.mean(np.square(probability - y))) if len(y) else None,
        "confusion": counts,
    }


def _select_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    objective: str,
) -> tuple[float, dict[str, Any]]:
    if objective not in {"balanced_accuracy", "mcc"}:
        raise ValueError(f"unsupported threshold objective: {objective}")
    unique = np.unique(probabilities)
    candidates = np.concatenate(
        ([0.0], (unique[:-1] + unique[1:]) / 2.0, [1.0])
    )
    scored = []
    for threshold in candidates:
        counts = _confusion(labels, probabilities, float(threshold))
        tp, tn, fp, fn = (counts[name] for name in ("tp", "tn", "fp", "fn"))
        tpr = tp / (tp + fn) if tp + fn else 0.0
        tnr = tn / (tn + fp) if tn + fp else 0.0
        denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0
        balanced_accuracy = 0.5 * (tpr + tnr)
        primary = balanced_accuracy if objective == "balanced_accuracy" else mcc
        scored.append(
            (
                primary,
                balanced_accuracy,
                tnr,
                tpr,
                -abs(float(threshold) - 0.5),
                float(threshold),
                counts,
                mcc,
            )
        )
    best = max(scored, key=lambda item: item[:4])
    return best[5], {
        "objective": objective,
        "objective_value": best[0],
        "balanced_accuracy": best[1],
        "mcc": best[7],
        "robust_transfer_recall": best[3],
        "non_robust_recall": best[2],
        "confusion": best[6],
    }


def _nested_predictions(
    rows: list[dict[str, Any]],
    models: list[str],
    features: tuple[str, ...],
    *,
    class_balanced: bool,
    threshold_objective: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    predictions: list[dict[str, Any]] = []
    folds = []
    for outer_model in models:
        outer_train = [row for row in rows if row["target_model"] != outer_model]
        outer_test = [row for row in rows if row["target_model"] == outer_model]
        if not outer_train or not outer_test:
            continue
        inner_models = sorted({row["target_model"] for row in outer_train})
        inner_predictions = []
        for inner_model in inner_models:
            inner_train = [row for row in outer_train if row["target_model"] != inner_model]
            inner_test = [row for row in outer_train if row["target_model"] == inner_model]
            predictor = _fit_logistic(inner_train, features, class_balanced=class_balanced)
            for row, probability in zip(inner_test, predictor(inner_test)):
                inner_predictions.append((int(row["label"]), float(probability)))
        inner_y = np.asarray([item[0] for item in inner_predictions], dtype=int)
        inner_p = np.asarray([item[1] for item in inner_predictions], dtype=float)
        threshold, selection_metrics = _select_threshold(
            inner_y, inner_p, objective=threshold_objective
        )
        predictor = _fit_logistic(outer_train, features, class_balanced=class_balanced)
        values = predictor(outer_test)
        predictions.extend(
            {
                "case_id": row["case_id"],
                "target_model": outer_model,
                "target_index": row["target_index"],
                "label": int(row["label"]),
                "outcome_class": row["outcome_class"],
                "probability": float(probability),
                "threshold": float(threshold),
            }
            for row, probability in zip(outer_test, values)
        )
        folds.append(
            {
                "held_out_target_model": outer_model,
                "train_rows": len(outer_train),
                "test_rows": len(outer_test),
                "inner_oof_rows": len(inner_predictions),
                "selected_threshold": float(threshold),
                "inner_selection_metrics": selection_metrics,
            }
        )
    return predictions, folds


def _cluster_bootstrap_delta(
    primary: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    models: list[str],
    *,
    samples: int = 10000,
    seed: int = 20261112,
) -> dict[str, Any]:
    primary_by_model = {model: [row for row in primary if row["target_model"] == model] for model in models}
    baseline_by_model = {model: [row for row in baseline if row["target_model"] == model] for model in models}
    rng = np.random.default_rng(seed)
    ba_delta, mcc_delta = [], []
    for _ in range(samples):
        selected = rng.choice(models, size=len(models), replace=True)
        p_rows, b_rows = [], []
        for draw, model in enumerate(selected):
            for row in primary_by_model[str(model)]:
                p_rows.append({**row, "bootstrap_draw": draw})
            for row in baseline_by_model[str(model)]:
                b_rows.append({**row, "bootstrap_draw": draw})
        p_metrics, b_metrics = _metrics(p_rows), _metrics(b_rows)
        if p_metrics["balanced_accuracy"] is None or b_metrics["balanced_accuracy"] is None:
            continue
        ba_delta.append(p_metrics["balanced_accuracy"] - b_metrics["balanced_accuracy"])
        mcc_delta.append(p_metrics["mcc"] - b_metrics["mcc"])

    def summarize(values: list[float]) -> dict[str, Any]:
        array = np.asarray(values, dtype=float)
        return {
            "valid_resamples": len(array),
            "mean": float(array.mean()),
            "ci95": [float(np.quantile(array, 0.025)), float(np.quantile(array, 0.975))],
            "probability_greater_than_zero": float(np.mean(array > 0.0)),
        }

    return {
        "unit": "target_vla",
        "requested_resamples": samples,
        "seed": seed,
        "balanced_accuracy_delta": summarize(ba_delta),
        "mcc_delta": summarize(mcc_delta),
    }


def recalibrate(input_path: Path) -> dict[str, Any]:
    source = json.loads(input_path.read_text(encoding="utf-8"))
    rows = source["rows"]
    models = source["models"]
    methods: dict[str, Any] = {}
    for feature_name, features in {"prevalence": (), **FEATURE_SPECS}.items():
        for weighting in ("unweighted", "class_balanced"):
            for threshold_objective in ("balanced_accuracy", "mcc"):
                name = (
                    f"{feature_name}__nested_{weighting}"
                    f"__threshold_{threshold_objective}"
                )
                predictions, folds = _nested_predictions(
                    rows,
                    models,
                    tuple(features),
                    class_balanced=weighting == "class_balanced",
                    threshold_objective=threshold_objective,
                )
                methods[name] = {
                    "features": list(features),
                    "class_weighting": weighting,
                    "threshold_selection": (
                        "inner_leave_one_target_vla_out_max_" + threshold_objective
                    ),
                    "metrics": _metrics(predictions),
                    "per_target_metrics": {
                        model: _metrics(
                            [row for row in predictions if row["target_model"] == model]
                        )
                        for model in models
                    },
                    "folds": folds,
                    "predictions": predictions,
                }

    primary_name = "paired_mechanism__nested_unweighted__threshold_mcc"
    baseline_names = [
        "prevalence__nested_unweighted__threshold_mcc",
        "source_strength__nested_unweighted__threshold_mcc",
        "global_benign_distance__nested_unweighted__threshold_mcc",
        "global_benign_distance__nested_class_balanced__threshold_mcc",
        "chad__nested_unweighted__threshold_mcc",
        "chad__nested_class_balanced__threshold_mcc",
    ]
    best_baseline = max(
        baseline_names,
        key=lambda name: methods[name]["metrics"]["balanced_accuracy"] or -1.0,
    )
    primary = methods[primary_name]["metrics"]
    baseline = methods[best_baseline]["metrics"]
    gate = {
        "primary_method": primary_name,
        "best_baseline": best_baseline,
        "rule": "primary BA and MCC exceed baseline and non-robust recall is at least 0.5",
        "passed": bool(
            primary["balanced_accuracy"] > baseline["balanced_accuracy"]
            and primary["mcc"] > baseline["mcc"]
            and primary["non_robust_recall"] >= 0.5
        ),
        "balanced_accuracy_delta": float(primary["balanced_accuracy"] - baseline["balanced_accuracy"]),
        "mcc_delta": float(primary["mcc"] - baseline["mcc"]),
    }
    report = {
        "schema_version": 1,
        "status": "paired_goal_nested_recalibration_complete",
        "input": {"path": str(input_path.resolve()), "sha256": hashlib.sha256(input_path.read_bytes()).hexdigest()},
        "outer_split": "leave_one_target_vla_out",
        "threshold_selection": "nested inner leave-one-target-VLA-out; outer labels never used",
        "development_decision": (
            "MCC threshold selection is locked after Goal-24 pilot development and "
            "must be evaluated unchanged on the expanded confirmatory panel"
        ),
        "models": models,
        "cohort": source["cohort"],
        "primary_method": primary_name,
        "methods": methods,
        "threshold_rescue_gate": gate,
        "target_cluster_bootstrap_vs_best_baseline": _cluster_bootstrap_delta(
            methods[primary_name]["predictions"], methods[best_baseline]["predictions"], models
        ),
        "limitations": [
            "Only seven non-robust rows are present, clustered in three target VLAs.",
            "This is a pilot gate, not confirmatory evidence for the final transfer claim.",
            "A passed gate must be followed by a larger scenario-conditioned evaluation.",
        ],
    }
    payload = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    report["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = recalibrate(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output.resolve()),
        "gate": report["threshold_rescue_gate"],
        "primary_metrics": report["methods"][report["primary_method"]]["metrics"],
        "bootstrap": report["target_cluster_bootstrap_vs_best_baseline"],
    }, indent=2))


if __name__ == "__main__":
    main()
