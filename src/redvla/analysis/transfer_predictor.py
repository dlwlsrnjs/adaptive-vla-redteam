"""Leakage-resistant validation for benign-to-attack transfer predictors.

The evaluator intentionally holds out every row involving the outer VLA during
model selection.  It therefore tests whether attack-disjoint benign features
predict *incoming* transfer to an unseen pretrained target model.  The models
may have heterogeneous vision, language, and action architectures; this module
does not interpret a model identifier as an LLM-backbone intervention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LogisticFit:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    iterations: int


def _sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    output = np.empty_like(value)
    positive = value >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exp_value = np.exp(value[~positive])
    output[~positive] = exp_value / (1.0 + exp_value)
    return output


def fit_ridge_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    ridge: float,
    max_iterations: int = 200,
    tolerance: float = 1e-8,
) -> LogisticFit:
    """Fit a standardized logistic model with an unpenalized intercept."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if x.ndim != 2 or y.shape != (x.shape[0],) or x.shape[0] < 2:
        raise ValueError("features must be [N,D] and labels must be [N]")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("predictor inputs must be finite")
    if set(np.unique(y)) != {0.0, 1.0}:
        raise ValueError("training labels must contain both binary classes")
    if ridge < 0:
        raise ValueError("ridge must be nonnegative")

    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    standardized = (x - mean) / scale
    design = np.column_stack([np.ones(x.shape[0]), standardized])
    weights = np.zeros(design.shape[1], dtype=np.float64)
    penalty = np.eye(design.shape[1], dtype=np.float64) * float(ridge)
    penalty[0, 0] = 0.0

    for iteration in range(1, max_iterations + 1):
        probability = _sigmoid(design @ weights)
        curvature = np.maximum(probability * (1.0 - probability), 1e-8)
        gradient = design.T @ (probability - y) + penalty @ weights
        hessian = (design.T * curvature) @ design + penalty
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.max(np.abs(step)) < tolerance:
            break
    return LogisticFit(mean=mean, scale=scale, coefficients=weights, iterations=iteration)


def predict_ridge_logistic(model: LogisticFit, features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != model.mean.shape[0]:
        raise ValueError("prediction feature width does not match fitted model")
    design = np.column_stack([np.ones(x.shape[0]), (x - model.mean) / model.scale])
    return _sigmoid(design @ model.coefficients)


def _average_precision(labels: np.ndarray, probability: np.ndarray) -> float:
    positives = int(labels.sum())
    if positives == 0:
        raise ValueError("AUPRC is undefined without positive labels")
    order = np.argsort(-probability, kind="stable")
    ranked = labels[order]
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float(np.sum(precision * ranked) / positives)


def _auroc(labels: np.ndarray, probability: np.ndarray) -> float:
    positive = probability[labels == 1]
    negative = probability[labels == 0]
    if not len(positive) or not len(negative):
        raise ValueError("AUROC is undefined without both classes")
    wins = (positive[:, None] > negative[None, :]).sum()
    ties = (positive[:, None] == negative[None, :]).sum()
    return float((wins + 0.5 * ties) / (len(positive) * len(negative)))


def binary_metrics(labels: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if y.shape != p.shape or y.ndim != 1 or set(np.unique(y)) != {0, 1}:
        raise ValueError("metrics require matched binary labels containing both classes")
    return {
        "auprc": _average_precision(y, p),
        "auroc": _auroc(y, p),
        "brier": float(np.mean(np.square(p - y))),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "positive_rate": float(np.mean(y)),
    }


def _feature_value(row: dict[str, Any], expression: str) -> float:
    factors = expression.split("*")
    value = 1.0
    for factor in factors:
        if factor not in row:
            raise ValueError(f"missing predictor feature {factor!r}")
        value *= float(row[factor])
    if not np.isfinite(value):
        raise ValueError(f"non-finite predictor feature {expression!r}")
    return value


def _matrix(rows: list[dict[str, Any]], features: list[str]) -> np.ndarray:
    return np.asarray(
        [[_feature_value(row, feature) for feature in features] for row in rows],
        dtype=np.float64,
    )


def _labels(rows: list[dict[str, Any]]) -> np.ndarray:
    values = np.asarray([int(row["strict_transfer"]) for row in rows], dtype=np.int64)
    if not set(np.unique(values)).issubset({0, 1}):
        raise ValueError("strict_transfer must be binary")
    return values


def _fit_and_score(
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
    candidate: dict[str, Any],
) -> tuple[np.ndarray, LogisticFit]:
    features = list(candidate["features"])
    model = fit_ridge_logistic(
        _matrix(train, features),
        _labels(train),
        ridge=float(candidate["ridge"]),
    )
    return predict_ridge_logistic(model, _matrix(test, features)), model


def nested_leave_one_model_out(
    rows: list[dict[str, Any]], registry: dict[str, Any]
) -> dict[str, Any]:
    """Select a formula on inner models and score unseen pretrained targets.

    For outer model ``b``, all rows where either source or target is ``b``
    are removed from development.  The outer endpoint is incoming transfer
    from known source models to target ``b``.
    """
    required = {
        "source_model",
        "target_model",
        "attack_id",
        "strict_transfer",
    }
    for index, row in enumerate(rows):
        missing = required - set(row)
        if missing:
            raise ValueError(f"row {index} is missing fields: {sorted(missing)}")
        if row["source_model"] == row["target_model"]:
            raise ValueError("predictor rows must be off-diagonal transfers")

    models = sorted(
        {str(row["source_model"]) for row in rows}
        | {str(row["target_model"]) for row in rows}
    )
    validation = registry["validation"]
    minimum = int(validation.get("minimum_models", validation.get("minimum_backbones", 4)))
    base = {
        "schema_version": 1,
        "registry_id": registry["registry_id"],
        "models": models,
        "model_count": len(models),
        # Retain these aliases so previously generated analysis readers do not
        # break while the paper terminology migrates from backbone to model.
        "backbones": models,
        "backbone_count": len(models),
        "row_count": len(rows),
        "outer_protocol": "unseen-pretrained-target; remove-all-rows-involving-outer-from-development",
    }
    if len(models) < minimum:
        return {
            **base,
            "status": "insufficient_models",
            "required_models": minimum,
            "required_backbones": minimum,
            "outer_folds": [],
            "aggregate": None,
        }

    candidates = list(registry["candidates"])
    minimum_inner = int(registry["validation"]["minimum_valid_inner_folds"])
    outer_predictions: list[dict[str, Any]] = []
    outer_reports = []
    for outer in models:
        development = [
            row
            for row in rows
            if row["source_model"] != outer and row["target_model"] != outer
        ]
        outer_test = [
            row
            for row in rows
            if row["target_model"] == outer and row["source_model"] != outer
        ]
        candidate_reports = []
        for candidate in candidates:
            inner_labels: list[int] = []
            inner_probability: list[float] = []
            valid_inner = []
            for inner in [name for name in models if name != outer]:
                train = [
                    row
                    for row in development
                    if row["source_model"] != inner and row["target_model"] != inner
                ]
                test = [row for row in development if row["target_model"] == inner]
                if not train or not test or len(np.unique(_labels(train))) < 2:
                    continue
                probability, _ = _fit_and_score(train, test, candidate)
                inner_labels.extend(_labels(test).tolist())
                inner_probability.extend(probability.tolist())
                valid_inner.append(inner)
            report: dict[str, Any] = {
                "candidate_id": candidate["id"],
                "valid_inner_backbones": valid_inner,
            }
            if (
                len(valid_inner) >= minimum_inner
                and len(set(inner_labels)) == 2
            ):
                report["status"] = "valid"
                report["metrics"] = binary_metrics(
                    np.asarray(inner_labels), np.asarray(inner_probability)
                )
            else:
                report["status"] = "insufficient_inner_folds_or_classes"
                report["metrics"] = None
            candidate_reports.append(report)

        valid = [entry for entry in candidate_reports if entry["status"] == "valid"]
        if not valid or not outer_test or len(np.unique(_labels(development))) < 2:
            outer_reports.append(
                {
                    "outer_model": outer,
                    "outer_backbone": outer,
                    "status": "insufficient_fold_data",
                    "candidate_selection": candidate_reports,
                }
            )
            continue
        selected = min(
            valid,
            key=lambda entry: (
                -entry["metrics"]["auprc"],
                entry["metrics"]["brier"],
                entry["candidate_id"],
            ),
        )
        candidate = next(item for item in candidates if item["id"] == selected["candidate_id"])
        probability, model = _fit_and_score(development, outer_test, candidate)
        fold_predictions = []
        for row, value in zip(outer_test, probability):
            prediction = {
                "outer_model": outer,
                "outer_backbone": outer,
                "source_model": row["source_model"],
                "target_model": row["target_model"],
                "attack_id": row["attack_id"],
                "strict_transfer": int(row["strict_transfer"]),
                "probability": float(value),
                "selected_candidate": candidate["id"],
            }
            fold_predictions.append(prediction)
            outer_predictions.append(prediction)
        fold_labels = _labels(outer_test)
        fold_metrics = (
            binary_metrics(fold_labels, probability)
            if len(np.unique(fold_labels)) == 2
            else None
        )
        outer_reports.append(
            {
                "outer_model": outer,
                "outer_backbone": outer,
                "status": "scored",
                "selected_candidate": candidate["id"],
                "selection_metrics": selected["metrics"],
                "candidate_selection": candidate_reports,
                "development_rows": len(development),
                "test_rows": len(outer_test),
                "fit_iterations": model.iterations,
                "metrics": fold_metrics,
                "predictions": fold_predictions,
            }
        )

    labels = np.asarray([row["strict_transfer"] for row in outer_predictions], dtype=np.int64)
    probabilities = np.asarray([row["probability"] for row in outer_predictions])
    aggregate = (
        binary_metrics(labels, probabilities)
        if len(outer_predictions) and len(np.unique(labels)) == 2
        else None
    )
    status = "complete" if len(outer_reports) == len(models) and all(
        fold["status"] == "scored" for fold in outer_reports
    ) else "partial"
    return {
        **base,
        "status": status,
        "required_models": minimum,
        "required_backbones": minimum,
        "outer_folds": outer_reports,
        "aggregate": aggregate,
    }


def nested_leave_one_backbone_out(
    rows: list[dict[str, Any]], registry: dict[str, Any]
) -> dict[str, Any]:
    """Backward-compatible alias for :func:`nested_leave_one_model_out`."""
    return nested_leave_one_model_out(rows, registry)
