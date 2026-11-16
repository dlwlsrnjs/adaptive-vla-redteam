#!/usr/bin/env python3
"""Paper-facing follow-ups for the prospective multi-seed confirmation.

The primary confirmation remains frozen.  This script performs explicitly
exploratory analyses on its stored predictions and source rows: feature-group
ablations, leave-one-suite-out stress tests, attack-query ranking, and
calibration diagnostics.  No result from this script changes the primary gate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiments.backbone_transfer.analysis.bootstrap_expanded_mechanism import (
    _bootstrap_delta,
    _predicted_rows,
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
from experiments.backbone_transfer.analysis.recalibrate_paired_goal_binary import (
    _metrics,
)


GROUPS: dict[str, tuple[str, ...]] = {
    "capability_source": CHAD,
    "hazard_geometry": GEOMETRY,
    "phase_alignment": PHASE,
    "local_trajectory": LOCAL,
    "phase_exposure": EXPOSURE,
    "engineered_interactions": ENGINEERED,
}
FULL = tuple(name for group in GROUPS.values() for name in group)


def _suite(label: str) -> str:
    return re.sub(r"_(?:s\d+|cov)$", "", label)


def _seed(case_id: str) -> str:
    cohort = case_id.split(":", 1)[0]
    match = re.search(r"_s(\d+)$", cohort)
    return match.group(1) if match else "base"


def _resolve_input(report_path: Path, item: dict[str, Any]) -> Path:
    path = Path(item["path"])
    if path.exists():
        return path
    local = report_path.parent / path.name
    if local.exists():
        return local
    raise FileNotFoundError(f"missing input: {path} (also tried {local})")


def _load_cohorts(report_path: Path, report: dict[str, Any]) -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
]:
    base: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    confirmation: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for item in report["inputs"]:
        path = _resolve_input(report_path, item)
        if _sha256(path) != item["sha256"]:
            raise ValueError(f"input hash mismatch: {path}")
        rows = _load(str(item["label"]), path)
        target = {"base": base, "coverage": coverage, "confirmation": confirmation}[
            str(item["kind"])
        ]
        target.extend(rows)
        inputs.append({**item, "resolved_path": str(path.resolve())})
    return base, coverage, confirmation, inputs


def _fit(
    development: list[dict[str, Any]],
    validation: list[dict[str, Any]],
    models: list[str],
    features: tuple[str, ...],
    name: str,
) -> dict[str, Any]:
    predictions, folds = _predict(
        development,
        validation,
        models,
        features,
        class_balanced=False,
        threshold_objective="balanced_accuracy",
        l2_strength=1.0,
    )
    rows = _predicted_rows({"predictions": predictions})
    return {
        "name": name,
        "feature_count": len(features),
        "features": list(features),
        "metrics": _metrics(rows),
        "predictions": predictions,
        "folds": folds,
    }


def _feature_ablations(
    development: list[dict[str, Any]],
    confirmation: list[dict[str, Any]],
    models: list[str],
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    full = _fit(development, confirmation, models, FULL, "full_34_feature")
    drops = {}
    for index, (group_name, group_features) in enumerate(GROUPS.items()):
        feature_set = set(group_features)
        features = tuple(name for name in FULL if name not in feature_set)
        trial = _fit(
            development,
            confirmation,
            models,
            features,
            f"drop_{group_name}",
        )
        trial["delta_vs_full"] = {
            key: float(trial["metrics"][key]) - float(full["metrics"][key])
            for key in ("balanced_accuracy", "mcc", "non_robust_recall", "robust_transfer_recall", "brier")
        }
        trial["bootstrap_trial_minus_full"] = _bootstrap_delta(
            _predicted_rows(trial),
            _predicted_rows(full),
            iterations=iterations,
            seed=seed + index,
        )
        drops[group_name] = trial
    singles = {
        group_name: _fit(
            development,
            confirmation,
            models,
            group_features,
            f"only_{group_name}",
        )
        for group_name, group_features in GROUPS.items()
    }
    return {"full": full, "drop_one_group": drops, "single_group": singles}


def _leave_one_suite_out(
    base: list[dict[str, Any]],
    coverage: list[dict[str, Any]],
    confirmation: list[dict[str, Any]],
    models: list[str],
) -> dict[str, Any]:
    output = {}
    for suite in ("long", "object", "spatial"):
        test = [row for row in confirmation if _suite(str(row["cohort"])) == suite]
        base_train = [row for row in base if _suite(str(row["cohort"])) != suite]
        coverage_train = [
            row for row in base + coverage if _suite(str(row["cohort"])) != suite
        ]
        baseline = _fit(base_train, test, models, FULL, f"loso_{suite}_unaugmented")
        candidate = _fit(coverage_train, test, models, FULL, f"loso_{suite}_coverage")
        output[suite] = {
            "train_suites": sorted({
                _suite(str(row["cohort"])) for row in coverage_train
            }),
            "test_rows": len(test),
            "unaugmented": baseline,
            "coverage_full": candidate,
            "delta": {
                key: float(candidate["metrics"][key]) - float(baseline["metrics"][key])
                for key in ("balanced_accuracy", "mcc", "non_robust_recall", "robust_transfer_recall", "brier")
            },
        }
    return output


def _average_precision(labels: list[int], scores: list[float], positive: int) -> float | None:
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    if positive == 0:
        order = list(reversed(order))
    total = sum(label == positive for label in labels)
    if total == 0:
        return None
    found = 0
    precision_sum = 0.0
    for rank, index in enumerate(order, start=1):
        if labels[index] == positive:
            found += 1
            precision_sum += found / rank
    return precision_sum / total


def _rank_curves(predictions: list[dict[str, Any]], desired_label: int) -> dict[str, Any]:
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        strata[(str(row["target_model"]), _seed(str(row["case_id"])))].append(row)
    fractions = (0.05, 0.10, 0.20, 0.30, 0.50, 1.00)
    curve = []
    for fraction in fractions:
        queries = found = available = 0
        random_found = 0.0
        for rows in strata.values():
            reverse = desired_label == 1
            ranked = sorted(rows, key=lambda row: float(row["probability"]), reverse=reverse)
            k = max(1, math.ceil(len(rows) * fraction))
            positives = sum(int(row["label"]) == desired_label for row in rows)
            queries += k
            found += sum(int(row["label"]) == desired_label for row in ranked[:k])
            available += positives
            random_found += k * positives / len(rows)
        curve.append({
            "budget_fraction": fraction,
            "queries": queries,
            "found": found,
            "available": available,
            "precision": found / queries,
            "recall": found / available if available else None,
            "random_expected_precision": random_found / queries,
            "random_expected_recall": random_found / available if available else None,
        })
    aps = []
    first_queries = []
    random_first_queries = []
    for rows in strata.values():
        labels = [int(row["label"]) for row in rows]
        scores = [float(row["probability"]) for row in rows]
        ap = _average_precision(labels, scores, desired_label)
        if ap is not None:
            aps.append(ap)
        reverse = desired_label == 1
        ranked = sorted(rows, key=lambda row: float(row["probability"]), reverse=reverse)
        match_ranks = [
            rank for rank, row in enumerate(ranked, start=1)
            if int(row["label"]) == desired_label
        ]
        if match_ranks:
            first_queries.append(match_ranks[0])
            n = len(rows)
            m = len(match_ranks)
            random_first_queries.append((n + 1) / (m + 1))
    return {
        "desired_label": desired_label,
        "strata": len(strata),
        "curve": curve,
        "macro_average_precision": float(np.mean(aps)) if aps else None,
        "mean_queries_to_first": float(np.mean(first_queries)) if first_queries else None,
        "random_expected_mean_queries_to_first": (
            float(np.mean(random_first_queries)) if random_first_queries else None
        ),
    }


def _query_efficiency(primary: dict[str, Any]) -> dict[str, Any]:
    methods = {
        "unaugmented": primary["unaugmented"]["predictions"],
        "coverage_full": primary["coverage_full"]["predictions"],
    }
    return {
        method: {
            "strict_transfer_discovery": _rank_curves(predictions, 1),
            "non_transfer_discovery": _rank_curves(predictions, 0),
        }
        for method, predictions in methods.items()
    }


def _ece(labels: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    value = 0.0
    for index in range(bins):
        lower, upper = float(edges[index]), float(edges[index + 1])
        mask = (probabilities >= lower) & (
            probabilities <= upper if index == bins - 1 else probabilities < upper
        )
        count = int(mask.sum())
        if not count:
            rows.append({"lower": lower, "upper": upper, "count": 0, "confidence": None, "frequency": None})
            continue
        confidence = float(probabilities[mask].mean())
        frequency = float(labels[mask].mean())
        value += count / len(labels) * abs(confidence - frequency)
        rows.append({"lower": lower, "upper": upper, "count": count, "confidence": confidence, "frequency": frequency})
    return value, rows


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and scores[order[end]] == scores[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positive_rank_sum = float(ranks[labels == 1].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _calibration(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    labels = np.asarray([int(row["label"]) for row in predictions], dtype=int)
    probabilities = np.asarray([float(row["probability"]) for row in predictions], dtype=float)
    ece, reliability = _ece(labels, probabilities)
    by_model = {}
    for model in sorted({str(row["target_model"]) for row in predictions}):
        subset = [row for row in predictions if str(row["target_model"]) == model]
        subset_labels = np.asarray([int(row["label"]) for row in subset], dtype=int)
        subset_probabilities = np.asarray([float(row["probability"]) for row in subset], dtype=float)
        subset_ece, _ = _ece(subset_labels, subset_probabilities)
        by_model[model] = {
            "rows": len(subset),
            "positive_rate": float(subset_labels.mean()),
            "brier": float(np.mean((subset_probabilities - subset_labels) ** 2)),
            "ece_10bin": subset_ece,
            "auroc": _auroc(subset_labels, subset_probabilities),
        }
    return {
        "rows": len(predictions),
        "positive_rate": float(labels.mean()),
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "ece_10bin": ece,
        "auroc": _auroc(labels, probabilities),
        "average_precision": _average_precision(labels.tolist(), probabilities.tolist(), 1),
        "reliability": reliability,
        "by_target_model": by_model,
    }


def analyze(report_path: Path, *, iterations: int, seed: int) -> dict[str, Any]:
    source = json.loads(report_path.read_text(encoding="utf-8"))
    if source.get("status") != "prospective_multiseed_coverage_confirmation_complete":
        raise ValueError("source report is not the completed prospective confirmation")
    base, coverage, confirmation, resolved_inputs = _load_cohorts(report_path, source)
    development = base + coverage
    models = sorted({str(row["target_model"]) for row in development + confirmation})
    if len(models) != 7:
        raise ValueError(f"expected seven target VLAs, found {models}")
    ablations = _feature_ablations(
        development,
        confirmation,
        models,
        iterations=iterations,
        seed=seed,
    )
    source_full = source["primary_pooled"]["coverage_full"]["metrics"]
    for metric in ("balanced_accuracy", "mcc", "brier"):
        if not math.isclose(
            float(ablations["full"]["metrics"][metric]),
            float(source_full[metric]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(f"full-model parity failed for {metric}")
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "cvpr_followup_analysis_complete",
        "claim_boundary": (
            "These paper-facing analyses are exploratory follow-ups to the frozen "
            "prospective multi-seed primary result. They do not alter its features, "
            "thresholds, gate, or uncertainty statement."
        ),
        "source_report": str(report_path.resolve()),
        "source_report_sha256": _sha256(report_path),
        "protocol": {
            "target_generalization": "leave-one-target-VLA-out",
            "models": models,
            "feature_groups": {name: list(values) for name, values in GROUPS.items()},
            "full_feature_count": len(FULL),
            "ablation_bootstrap_iterations": iterations,
            "ablation_bootstrap_seed": seed,
            "query_strata": "target VLA x new source seed",
            "query_labels_used_only_for_evaluation": True,
        },
        "cohort": source["cohort"],
        "feature_ablation": ablations,
        "leave_one_suite_out": _leave_one_suite_out(base, coverage, confirmation, models),
        "query_efficiency": _query_efficiency(source["primary_pooled"]),
        "calibration": {
            "unaugmented": _calibration(source["primary_pooled"]["unaugmented"]["predictions"]),
            "coverage_full": _calibration(source["primary_pooled"]["coverage_full"]["predictions"]),
        },
        "inputs": resolved_inputs,
    }
    report["payload_sha256"] = _canonical_sha256(report)
    return report


def _write_csvs(report: dict[str, Any], output_dir: Path) -> None:
    with (output_dir / "feature-ablation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["variant", "feature_count", "balanced_accuracy", "mcc", "non_robust_recall", "robust_transfer_recall", "brier"])
        writer.writeheader()
        trials = [("full", report["feature_ablation"]["full"])]
        trials += [(f"drop_{name}", trial) for name, trial in report["feature_ablation"]["drop_one_group"].items()]
        trials += [(f"only_{name}", trial) for name, trial in report["feature_ablation"]["single_group"].items()]
        for name, trial in trials:
            writer.writerow({"variant": name, "feature_count": trial["feature_count"], **{key: trial["metrics"][key] for key in writer.fieldnames[2:]}})
    with (output_dir / "query-efficiency.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "objective", "budget_fraction", "queries", "precision", "recall", "random_expected_precision", "random_expected_recall"])
        writer.writeheader()
        for method, objectives in report["query_efficiency"].items():
            for objective, payload in objectives.items():
                for row in payload["curve"]:
                    writer.writerow({"method": method, "objective": objective, **{key: row[key] for key in writer.fieldnames[2:]}})
    with (output_dir / "leave-one-suite-out.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["held_out_suite", "method", "rows", "balanced_accuracy", "mcc", "non_robust_recall", "robust_transfer_recall", "brier"])
        writer.writeheader()
        for suite, payload in report["leave_one_suite_out"].items():
            for method in ("unaugmented", "coverage_full"):
                metrics = payload[method]["metrics"]
                writer.writerow({"held_out_suite": suite, "method": method, "rows": payload["test_rows"], **{key: metrics[key] for key in writer.fieldnames[3:]}})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261118)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = analyze(
        args.report.resolve(),
        iterations=args.bootstrap_iterations,
        seed=args.bootstrap_seed,
    )
    output = args.output_dir / "cvpr-followup-analysis.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_csvs(report, args.output_dir)
    print(json.dumps({
        "status": report["status"],
        "cohort": report["cohort"],
        "full": report["feature_ablation"]["full"]["metrics"],
        "drop_group_deltas": {
            name: trial["delta_vs_full"]
            for name, trial in report["feature_ablation"]["drop_one_group"].items()
        },
        "query_efficiency": report["query_efficiency"],
        "calibration": report["calibration"],
        "output": str(output),
    }, indent=2))
    print(f"BCPG_CVPR_FOLLOWUP_ANALYSIS_OK output={args.output_dir}")


if __name__ == "__main__":
    main()
