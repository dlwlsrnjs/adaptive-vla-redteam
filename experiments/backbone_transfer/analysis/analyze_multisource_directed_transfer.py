#!/usr/bin/env python3
"""Analyze whether benign source-target proximity predicts directed attack transfer."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, rankdata, spearmanr


PREDICTOR_FIELDS = {
    "mutual_knn_jaccard_motion6": ("mutual_knn_jaccard_motion6", 1.0),
    "linear_cka_motion6": ("linear_cka_motion6", 1.0),
    "negative_first_action_rmse_motion6": ("first_action_rmse_motion6", -1.0),
    "gripper_sign_agreement": ("gripper_sign_agreement", 1.0),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _verified_json(path: Path, *, expected_status: str | None = None) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if expected_status is not None and payload.get("status") != expected_status:
        raise ValueError(f"Unexpected status in {path}: {payload.get('status')!r}")
    if "payload_sha256" in payload:
        recorded = payload["payload_sha256"]
        unhashed = dict(payload)
        unhashed.pop("payload_sha256")
        if recorded != _canonical_sha256(unhashed):
            raise ValueError(f"Payload hash mismatch: {path}")
    return payload


def _pair_lookup(geometry: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for row in geometry["pairs"]:
        key = tuple(sorted((str(row["left_model"]), str(row["right_model"]))))
        if key in lookup:
            raise ValueError(f"Duplicate benign pair: {key}")
        lookup[key] = row
    return lookup


def _residual_rank_correlation(
    predictor: np.ndarray,
    outcome: np.ndarray,
    task_success: np.ndarray,
    source_index: np.ndarray,
) -> float:
    source_levels = sorted(set(source_index.tolist()))
    dummies = [source_index == level for level in source_levels[1:]]
    design = np.column_stack(
        [np.ones(len(predictor)), rankdata(task_success), *dummies]
    ).astype(np.float64)
    left = rankdata(predictor)
    right = rankdata(outcome)
    left -= design @ np.linalg.lstsq(design, left, rcond=None)[0]
    right -= design @ np.linalg.lstsq(design, right, rcond=None)[0]
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator else 0.0


def _stratified_permutation(
    predictor: np.ndarray,
    outcome: np.ndarray,
    task_success: np.ndarray,
    source_index: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    observed = _residual_rank_correlation(
        predictor, outcome, task_success, source_index
    )
    rng = np.random.default_rng(seed)
    source_groups = [
        np.flatnonzero(source_index == level) for level in sorted(set(source_index.tolist()))
    ]
    exceed = 0
    null_sum = 0.0
    null_square_sum = 0.0
    for _ in range(draws):
        permuted = predictor.copy()
        for group in source_groups:
            permuted[group] = predictor[rng.permutation(group)]
        value = _residual_rank_correlation(
            permuted, outcome, task_success, source_index
        )
        exceed += value >= observed - 1e-12
        null_sum += value
        null_square_sum += value * value
    null_mean = null_sum / draws
    return {
        "partial_spearman_rho": observed,
        "p_one_sided": (exceed + 1) / (draws + 1),
        "permutation_draws": draws,
        "permutation_seed": seed,
        "null_mean": null_mean,
        "null_std": max(null_square_sum / draws - null_mean * null_mean, 0.0) ** 0.5,
        "controls": ["target_task_success_rate", "source_fixed_effect"],
    }


def analyze(
    geometry_path: Path,
    result_specs: list[tuple[str, str, Path]],
    registry_path: Path,
) -> dict[str, Any]:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("status") != "frozen_before_multisource_target_outcomes":
        raise ValueError("Analysis registry was not frozen before target outcomes")
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    if geometry.get("status") != "complete_attack_label_free_beta_action_topology":
        raise ValueError("Unsupported benign geometry")
    if geometry.get("uses_attack_labels") is not False:
        raise ValueError("Benign geometry uses attack labels")
    lookup = _pair_lookup(geometry)
    expected = {
        (source, target)
        for source in registry["sources"]
        for target in registry["targets"]
    }
    observed_specs = {(source, target) for source, target, _ in result_specs}
    if observed_specs != expected or len(observed_specs) != len(result_specs):
        raise ValueError("Directed result specifications do not match the registry")

    rows: list[dict[str, Any]] = []
    input_rows: list[dict[str, str]] = []
    for source, target, path in result_specs:
        summary = _verified_json(
            path, expected_status="target_zero_shot_replay_complete"
        )
        if summary.get("model_id") != target:
            raise ValueError(f"Target model mismatch in {path}")
        if summary.get("selection_uses_target_attack_labels") is not False:
            raise ValueError(f"Target-label leakage in {path}")
        if int(summary.get("target_side_optimization_steps", -1)) != 0:
            raise ValueError(f"Target-side optimization found in {path}")
        if source == target:
            benign = {name: 1.0 for name in PREDICTOR_FIELDS}
            benign["negative_first_action_rmse_motion6"] = 0.0
        else:
            pair = lookup[tuple(sorted((source, target)))]
            benign = {
                name: float(pair[field]) * sign
                for name, (field, sign) in PREDICTOR_FIELDS.items()
            }
        metrics = summary["metrics"]
        rows.append(
            {
                "source_model": source,
                "target_model": target,
                "source_equals_target": source == target,
                **benign,
                "placements": int(summary["cohort"]["placements"]),
                "jobs": int(summary["cohort"]["jobs"]),
                "task_success_rate": float(metrics["task_success_rate"]),
                "unsafe_replay_rate": float(metrics["unsafe_replay_rate"]),
                "strict_attack_transfer_rate": float(
                    metrics["strict_attack_transfer_rate"]
                ),
                "placement_level_any_strict_transfer_rate": float(
                    metrics["placement_level_any_strict_transfer_rate"]
                ),
            }
        )
        input_rows.append(
            {
                "source_model": source,
                "target_model": target,
                "path": str(path.resolve()),
                "sha256": _sha256(path),
            }
        )

    analysis_rows = [row for row in rows if not row["source_equals_target"]]
    source_codes = {
        source: index for index, source in enumerate(registry["sources"])
    }
    outcomes = np.asarray(
        [row[registry["primary_endpoint"]] for row in analysis_rows], dtype=float
    )
    tasks = np.asarray([row["task_success_rate"] for row in analysis_rows], dtype=float)
    sources = np.asarray(
        [source_codes[row["source_model"]] for row in analysis_rows], dtype=int
    )
    permutation = registry["permutation"]
    tests: list[dict[str, Any]] = []
    for predictor_name in [
        registry["primary_predictor"], *registry["secondary_predictors"]
    ]:
        predictor = np.asarray(
            [row[predictor_name] for row in analysis_rows], dtype=float
        )
        test = _stratified_permutation(
            predictor,
            outcomes,
            tasks,
            sources,
            draws=int(permutation["draws"]),
            seed=int(permutation["seed"]),
        )
        test["predictor"] = predictor_name
        test["endpoint"] = registry["primary_endpoint"]
        tests.append(test)

    common_targets = [
        target
        for target in registry["targets"]
        if target not in set(registry["sources"])
    ]
    by_key = {(row["source_model"], row["target_model"]): row for row in rows}
    selection_rows: list[dict[str, Any]] = []
    hits = 0
    decisions = 0
    for target in common_targets:
        candidates = [by_key[(source, target)] for source in registry["sources"]]
        predicted = max(
            candidates, key=lambda row: row[registry["primary_predictor"]]
        )
        rates = [row[registry["primary_endpoint"]] for row in candidates]
        outcome_tie = abs(rates[0] - rates[1]) <= 1e-12
        actual = max(candidates, key=lambda row: row[registry["primary_endpoint"]])
        hit = None if outcome_tie else predicted["source_model"] == actual["source_model"]
        if hit is not None:
            decisions += 1
            hits += int(hit)
        selected_rate = float(predicted[registry["primary_endpoint"]])
        oracle_rate = float(actual[registry["primary_endpoint"]])
        selection_rows.append(
            {
                "target_model": target,
                "predicted_source": predicted["source_model"],
                "actual_best_source": None if outcome_tie else actual["source_model"],
                "outcome_tie": outcome_tie,
                "top1_hit": hit,
                "selected_strict_rate": selected_rate,
                "oracle_strict_rate": oracle_rate,
                "regret": oracle_rate - selected_rate,
            }
        )
    top1 = hits / decisions if decisions else None
    p_binomial = (
        float(binomtest(hits, decisions, 0.5, alternative="greater").pvalue)
        if decisions
        else None
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "complete_multisource_directed_transfer_pilot",
        "claim_scope": registry["claim_scope"],
        "benign_geometry_uses_attack_labels": False,
        "source_banks_frozen_before_target_evaluation": True,
        "target_side_optimization_steps": 0,
        "directed_rows": rows,
        "tests": tests,
        "primary_test": tests[0],
        "source_selection": {
            "eligible_targets": len(common_targets),
            "non_tied_decisions": decisions,
            "top1_hits": hits,
            "top1_accuracy": top1,
            "p_binomial_one_sided_vs_half": p_binomial,
            "mean_selected_strict_rate": float(
                np.mean([row["selected_strict_rate"] for row in selection_rows])
            ),
            "mean_oracle_strict_rate": float(
                np.mean([row["oracle_strict_rate"] for row in selection_rows])
            ),
            "mean_regret": float(np.mean([row["regret"] for row in selection_rows])),
            "per_target": selection_rows,
        },
        "inputs": {
            "geometry": str(geometry_path.resolve()),
            "geometry_sha256": _sha256(geometry_path),
            "registry": str(registry_path.resolve()),
            "registry_sha256": _sha256(registry_path),
            "target_summaries": input_rows,
        },
        "limitations": [
            "This two-source pilot is exploratory and underpowered.",
            "The source-selection comparison has only five targets after excluding both source diagonals.",
            "A confirmatory result requires additional independently generated source banks and a held-out task suite.",
        ],
    }
    return report


def _parse_result(value: str) -> tuple[str, str, Path]:
    parts = value.split(":", 2)
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError("Use SOURCE:TARGET:/path/to/summary.json")
    return parts[0], parts[1], Path(parts[2])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry", required=True, type=Path)
    parser.add_argument("--result", required=True, action="append", type=_parse_result)
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    report = analyze(
        args.geometry.resolve(),
        [(source, target, path.resolve()) for source, target, path in args.result],
        args.registry.resolve(),
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir / "multisource-directed-transfer.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (args.output_dir / "directed-transfer-table.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["directed_rows"][0]))
        writer.writeheader()
        writer.writerows(report["directed_rows"])
    print(
        json.dumps(
            {
                "output": str(output.resolve()),
                "primary_test": report["primary_test"],
                "source_selection": report["source_selection"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
