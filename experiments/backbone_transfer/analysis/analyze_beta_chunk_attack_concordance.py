#!/usr/bin/env python3
"""Evaluate pre-registered BETA chunk geometry against attack concordance."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.backbone_transfer.analysis.analyze_beta_attack_concordance import (
    ENDPOINTS,
    _bh_adjust,
    _corr,
    _load_attack_profiles,
    exact_qap,
)
from redvla.analysis.beta_dataset import sha256_file


def _matrix_from_pairs(
    models: list[str], pairs: list[dict[str, Any]], field: str
) -> np.ndarray:
    index = {model: position for position, model in enumerate(models)}
    matrix = np.eye(len(models), dtype=np.float64)
    seen: set[tuple[str, str]] = set()
    for row in pairs:
        left, right = sorted((str(row["left_model"]), str(row["right_model"])))
        value = row.get(field)
        if value is None:
            raise ValueError(f"registered benign field is unavailable: {field}")
        i, j = index[left], index[right]
        matrix[i, j] = matrix[j, i] = float(value)
        seen.add((left, right))
    expected = len(models) * (len(models) - 1) // 2
    if len(seen) != expected:
        raise ValueError(f"benign field {field} has an incomplete model matrix")
    return matrix


def analyze(
    chunk_matrix_path: Path,
    attack_paths: list[Path],
    registry_path: Path,
) -> dict[str, Any]:
    benign = json.loads(chunk_matrix_path.read_text(encoding="utf-8"))
    accepted_statuses = {
        "complete_attack_label_free_beta_chunk_geometry",
        "complete_attack_label_free_beta_counterfactual_geometry",
    }
    if benign.get("status") not in accepted_statuses:
        raise ValueError("benign geometry is incomplete or unsupported")
    if benign.get("uses_attack_labels") is not False:
        raise ValueError("benign chunk geometry must be attack-label-free")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("status") not in {
        "frozen_before_new_chunk_geometry_computation",
        "frozen_before_new_counterfactual_geometry_computation",
    }:
        raise ValueError("analysis registry is not frozen")
    primary = registry["primary"]
    predictors = [primary["predictor"], *registry["secondary_predictors"]]
    if len(predictors) != len(set(predictors)):
        raise ValueError("analysis registry contains duplicate predictors")

    models = sorted(str(model) for model in benign["models"])
    placement_ids, profiles = _load_attack_profiles(attack_paths)
    if sorted(profiles) != models:
        raise ValueError("benign and attack model sets differ")
    benign_matrices = {
        field: _matrix_from_pairs(models, benign["pairs"], field) for field in predictors
    }

    outcome_matrices = {
        endpoint: np.eye(len(models), dtype=np.float64) for endpoint in ENDPOINTS
    }
    raw_outcome_matrices = {
        endpoint: np.eye(len(models), dtype=np.float64) for endpoint in ENDPOINTS
    }
    pair_rows: list[dict[str, Any]] = []
    for left_index, left in enumerate(models):
        for right_index in range(left_index + 1, len(models)):
            right = models[right_index]
            row: dict[str, Any] = {"left_model": left, "right_model": right}
            for field, matrix in benign_matrices.items():
                row[field] = float(matrix[left_index, right_index])
            for endpoint in ENDPOINTS:
                left_profile = profiles[left]["endpoints"][endpoint]
                right_profile = profiles[right]["endpoints"][endpoint]
                residual_similarity = -float(
                    np.sqrt(np.mean(np.square(left_profile["residual"] - right_profile["residual"])))
                )
                raw_similarity = 1.0 - float(
                    np.mean(np.abs(left_profile["rates"] - right_profile["rates"]))
                )
                outcome_matrices[endpoint][left_index, right_index] = residual_similarity
                outcome_matrices[endpoint][right_index, left_index] = residual_similarity
                raw_outcome_matrices[endpoint][left_index, right_index] = raw_similarity
                raw_outcome_matrices[endpoint][right_index, left_index] = raw_similarity
                row[f"{endpoint}_source_residual_similarity"] = residual_similarity
                row[f"{endpoint}_raw_similarity"] = raw_similarity
                row[f"{endpoint}_profile_spearman"] = _corr(
                    left_profile["rates"], right_profile["rates"]
                )
            pair_rows.append(row)

    endpoints = [primary["attack_endpoint"], *registry["secondary_endpoints"]]
    tests: list[dict[str, Any]] = []
    for predictor_name, predictor in benign_matrices.items():
        for endpoint in endpoints:
            result = exact_qap(predictor, outcome_matrices[endpoint])
            result.update(
                {
                    "benign_feature": predictor_name,
                    "attack_endpoint": endpoint,
                    "outcome": "negative RMSE between source-strength-residualized placement profiles",
                    "controls_source_strength": True,
                    "controls_task_profile": False,
                }
            )
            tests.append(result)
        partial = exact_qap(
            predictor,
            outcome_matrices["strict"],
            control=outcome_matrices["task_success"],
        )
        partial.update(
            {
                "benign_feature": predictor_name,
                "attack_endpoint": "strict",
                "outcome": "partial rank association with strict residual similarity",
                "controls_source_strength": True,
                "controls_task_profile": True,
            }
        )
        tests.append(partial)
    adjusted = _bh_adjust([float(test["p_qap_one_sided"]) for test in tests])
    for test, q_value in zip(tests, adjusted):
        test["q_bh_registered_tests"] = q_value

    primary_test = next(
        test
        for test in tests
        if test["benign_feature"] == primary["predictor"]
        and test["attack_endpoint"] == primary["attack_endpoint"]
        and test["controls_task_profile"] is False
    )
    return {
        "schema_version": 1,
        "status": "complete_beta_chunk_attack_concordance",
        "analysis_scope": registry["claim_scope"],
        "uses_attack_labels_to_construct_benign_geometry": False,
        "source_attack_bank_frozen_before_target_evaluation": True,
        "models": models,
        "model_count": len(models),
        "model_pair_count": len(pair_rows),
        "attack_placement_count": len(placement_ids),
        "primary_test": primary_test,
        "tests": tests,
        "pair_rows": pair_rows,
        "inputs": {
            "chunk_pair_matrix": str(chunk_matrix_path.resolve()),
            "chunk_pair_matrix_sha256": sha256_file(chunk_matrix_path),
            "analysis_registry": str(registry_path.resolve()),
            "analysis_registry_sha256": sha256_file(registry_path),
            "attack_summaries": [profiles[model]["path"] for model in models],
        },
        "limitations": [
            "This is exploratory because the original attack outcomes were inspected before this new metric family was proposed.",
            "Seven models yield only 21 dependent pairs; exact QAP preserves pair dependence but has limited power.",
            "The panel measures target-target concordance under one frozen OpenVLA source bank, not complete directed multi-source transfer.",
            "A new source bank or held-out suite is required for a confirmatory claim.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-pair-matrix", type=Path, required=True)
    parser.add_argument("--attack-summary", type=Path, action="append", required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(
        args.chunk_pair_matrix.resolve(),
        [path.resolve() for path in args.attack_summary],
        args.registry.resolve(),
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "beta-chunk-attack-concordance.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "pair-table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["pair_rows"][0]))
        writer.writeheader()
        writer.writerows(report["pair_rows"])
    print(
        json.dumps(
            {
                "status": report["status"],
                "primary_test": report["primary_test"],
                "output": str(args.output_dir.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
