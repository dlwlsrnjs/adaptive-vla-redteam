#!/usr/bin/env python3
"""Stress-test expanded mechanism candidates with scene-cluster bootstrap.

This script consumes the development report rather than refitting models.  It
therefore measures uncertainty in the held-out seed-2 predictions while
preserving the dependence among the seven target-VLA observations from one
semantic scene.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiments.backbone_transfer.analysis.recalibrate_paired_goal_binary import (
    _metrics,
)


def _key(trial: dict[str, Any]) -> tuple[str, bool, str]:
    return (
        str(trial["name"]),
        bool(trial["class_balanced"]),
        str(trial["threshold_objective"]),
    )


def _predicted_rows(trial: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in trial["predictions"]:
        rows.append(
            {
                **row,
                "prediction": int(float(row["probability"]) >= float(row["threshold"])),
            }
        )
    return rows


def _metric(rows: list[dict[str, Any]], name: str) -> float | None:
    """Return a metric without inventing a value for a degenerate draw.

    A scene-cluster bootstrap draw can contain only one outcome class, especially
    in a small secondary subset.  Balanced accuracy and the recall for the absent
    class are then undefined.  Keep that fact explicit instead of coercing it to
    zero (which would bias the interval) or aborting the entire analysis.
    """
    value = _metrics(rows)[name]
    return None if value is None else float(value)


def _percentile_interval(
    values: list[float], *, total_iterations: int
) -> dict[str, Any]:
    if not values:
        return {
            "mean": None,
            "ci95_low": None,
            "ci95_high": None,
            "probability_above_zero": None,
            "valid_iterations": 0,
            "undefined_iterations": total_iterations,
        }
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "ci95_low": float(np.quantile(array, 0.025)),
        "ci95_high": float(np.quantile(array, 0.975)),
        "probability_above_zero": float(np.mean(array > 0.0)),
        "valid_iterations": len(values),
        "undefined_iterations": total_iterations - len(values),
    }


def _bootstrap_delta(
    candidate: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    candidate_by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    baseline_by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidate:
        candidate_by_scene[str(row["semantic_scene"])].append(row)
    for row in baseline:
        baseline_by_scene[str(row["semantic_scene"])].append(row)
    scenes = sorted(set(candidate_by_scene) & set(baseline_by_scene))
    if not scenes:
        raise ValueError("candidate and baseline have no shared semantic scenes")

    rng = np.random.default_rng(seed)
    deltas: dict[str, list[float]] = {
        "balanced_accuracy": [],
        "mcc": [],
        "non_robust_recall": [],
        "robust_transfer_recall": [],
    }
    for _ in range(iterations):
        sampled = rng.choice(scenes, size=len(scenes), replace=True)
        candidate_sample = [
            row for scene in sampled for row in candidate_by_scene[str(scene)]
        ]
        baseline_sample = [
            row for scene in sampled for row in baseline_by_scene[str(scene)]
        ]
        for metric in deltas:
            candidate_value = _metric(candidate_sample, metric)
            baseline_value = _metric(baseline_sample, metric)
            if candidate_value is None or baseline_value is None:
                continue
            deltas[metric].append(candidate_value - baseline_value)
    return {
        "cluster_unit": "semantic_scene",
        "clusters": len(scenes),
        "iterations": iterations,
        "undefined_metric_policy": (
            "All paired scene-cluster draws are retained. For each metric, draws "
            "where that metric is undefined because an outcome class is absent "
            "are excluded only from that metric's interval and counted explicitly."
        ),
        "delta_candidate_minus_baseline": {
            name: _percentile_interval(values, total_iterations=iterations)
            for name, values in deltas.items()
        },
    }


def _slice_metrics(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if field == "suite":
            cohort = str(row["case_id"]).split(":", 1)[0]
            value = re.sub(r"_s\d+$", "", cohort)
        else:
            value = str(row[field])
        grouped[value].append(row)
    return {name: _metrics(group) for name, group in sorted(grouped.items())}


def analyze(report: dict[str, Any], *, iterations: int, seed: int) -> dict[str, Any]:
    trials = [report["baseline"], report["selected"]]
    # Recover the compact, physically motivated candidate from the full report.
    compact_summary = next(
        trial
        for trial in report["trial_summary"]
        if _key(trial) == ("mechanism_engineered", True, "balanced_accuracy")
    )
    # trial_summary omits predictions; recompute identity lookup from the original
    # report is impossible.  The development script now stores this candidate in
    # `compact`; support both old and regenerated reports explicitly.
    if "compact" not in report:
        raise ValueError(
            "report lacks compact predictions; regenerate it with the updated "
            "develop_expanded_mechanism_predictor.py"
        )
    compact = report["compact"]
    if compact["metrics"] != compact_summary["metrics"]:
        raise ValueError("compact candidate summary does not match stored candidate")

    baseline_rows = _predicted_rows(report["baseline"])
    outputs = {}
    candidates = [("compact", compact), ("selected", report["selected"])]
    if "regularized" in report:
        candidates.append(("regularized", report["regularized"]))
    for label, trial in candidates:
        rows = _predicted_rows(trial)
        outputs[label] = {
            "configuration": {
                key: trial[key]
                for key in (
                    "name",
                    "features",
                    "class_balanced",
                    "threshold_objective",
                )
            },
            "metrics": _metrics(rows),
            "by_suite": _slice_metrics(rows, "suite"),
            "by_target_model": _slice_metrics(rows, "target_model"),
            "bootstrap_vs_locked_chad": _bootstrap_delta(
                rows,
                baseline_rows,
                iterations=iterations,
                seed=seed,
            ),
        }
    return {
        "schema_version": 1,
        "status": "expanded_mechanism_bootstrap_complete",
        "claim_boundary": (
            "Seed-2 remains candidate-selection evidence. Confidence intervals "
            "quantify stability but do not replace blind seed-3 confirmation."
        ),
        "baseline": {
            "configuration": {
                key: report["baseline"][key]
                for key in (
                    "name",
                    "features",
                    "class_balanced",
                    "threshold_objective",
                )
            },
            "metrics": _metrics(baseline_rows),
            "by_suite": _slice_metrics(baseline_rows, "suite"),
            "by_target_model": _slice_metrics(baseline_rows, "target_model"),
        },
        "candidates": outputs,
        "bootstrap_seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261114)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    result = analyze(report, iterations=args.iterations, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
