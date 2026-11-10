#!/usr/bin/env python3
"""Test directed source-to-target benign similarity against attack transfer."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.backbone_transfer.analysis.analyze_beta_attack_concordance import (
    _bh_adjust,
    _corr,
    _load_attack_profiles,
    exact_vector_permutation,
)
from redvla.analysis.beta_dataset import sha256_file


FEATURES = {
    "source_knn_motion6": ("mutual_knn_jaccard_motion6", 1.0),
    "source_cka_motion6": ("linear_cka_motion6", 1.0),
    "source_action_rmse_motion6": ("first_action_rmse_motion6", -1.0),
    "source_gripper_agreement": ("gripper_sign_agreement", 1.0),
}


def analyze(
    pair_matrix_path: Path,
    attack_paths: list[Path],
    registry_path: Path,
) -> dict[str, Any]:
    benign = json.loads(pair_matrix_path.read_text(encoding="utf-8"))
    if benign.get("status") != "complete_attack_label_free_beta_action_topology":
        raise ValueError("source-anchor action topology is incomplete")
    if benign.get("uses_attack_labels") is not False:
        raise ValueError("source-anchor geometry must be attack-label-free")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("status") != "frozen_before_same-union-source-anchor-analysis":
        raise ValueError("source-anchor registry is not frozen")
    source = str(registry["source_model"])
    if source not in benign["models"]:
        raise ValueError("registered source model is absent from benign geometry")

    _, profiles = _load_attack_profiles(attack_paths)
    targets = sorted(profiles)
    expected_models = sorted([source, *targets])
    if sorted(str(model) for model in benign["models"]) != expected_models:
        raise ValueError("source-anchor geometry must contain the source plus all targets")

    source_rows: dict[str, dict[str, Any]] = {}
    for row in benign["pairs"]:
        left, right = str(row["left_model"]), str(row["right_model"])
        if source == left:
            source_rows[right] = row
        elif source == right:
            source_rows[left] = row
    if sorted(source_rows) != targets:
        raise ValueError("source-anchor pair rows do not cover all targets")

    predictors = {
        name: np.asarray(
            [direction * float(source_rows[target][field]) for target in targets],
            dtype=np.float64,
        )
        for name, (field, direction) in FEATURES.items()
    }
    outcomes = {
        endpoint: np.asarray(
            [profiles[target]["endpoints"][endpoint]["mean"] for target in targets],
            dtype=np.float64,
        )
        for endpoint in ("strict", "unsafe", "task_success")
    }
    outcomes["strict_given_task_success"] = np.divide(
        outcomes["strict"],
        outcomes["task_success"],
        out=np.zeros_like(outcomes["strict"]),
        where=outcomes["task_success"] > 0,
    )
    outcomes["source_profile_alignment"] = np.asarray(
        [
            _corr(
                profiles[target]["endpoints"]["strict"]["rates"],
                profiles[target]["endpoints"]["strict"]["source_strength"],
            )
            for target in targets
        ],
        dtype=np.float64,
    )

    tests: list[dict[str, Any]] = []
    for feature, predictor in predictors.items():
        for endpoint, outcome in outcomes.items():
            result = exact_vector_permutation(predictor, outcome)
            result.update(
                {
                    "benign_feature": feature,
                    "attack_endpoint": endpoint,
                    "controls_task_capability": endpoint == "strict_given_task_success",
                    "method": "rank association with exact target-label permutation",
                }
            )
            tests.append(result)
        partial = exact_vector_permutation(
            predictor, outcomes["strict"], control=outcomes["task_success"]
        )
        partial.update(
            {
                "benign_feature": feature,
                "attack_endpoint": "strict",
                "controls_task_capability": True,
                "method": "partial rank association controlling target task success",
            }
        )
        tests.append(partial)
    adjusted = _bh_adjust([float(test["p_exact_one_sided"]) for test in tests])
    for test, q_value in zip(tests, adjusted):
        test["q_bh_registered_tests"] = q_value

    primary = registry["primary"]
    primary_test = next(
        test
        for test in tests
        if test["benign_feature"] == primary["predictor"]
        and test["attack_endpoint"] == primary["attack_endpoint"]
        and test["controls_task_capability"] is primary["controls_task_capability"]
        and test["method"] == "partial rank association controlling target task success"
    )
    target_rows = []
    for index, target in enumerate(targets):
        row: dict[str, Any] = {"target_model": target}
        row.update({feature: float(values[index]) for feature, values in predictors.items()})
        row.update({endpoint: float(values[index]) for endpoint, values in outcomes.items()})
        target_rows.append(row)

    return {
        "schema_version": 1,
        "status": "complete_beta_source_anchor_concordance",
        "analysis_scope": registry["claim_scope"],
        "source_model": source,
        "targets": targets,
        "target_count": len(targets),
        "matched_benign_sample_count": benign["sample_count"],
        "primary_test": primary_test,
        "tests": tests,
        "target_rows": target_rows,
        "inputs": {
            "benign_pair_matrix": str(pair_matrix_path.resolve()),
            "benign_pair_matrix_sha256": sha256_file(pair_matrix_path),
            "registry": str(registry_path.resolve()),
            "registry_sha256": sha256_file(registry_path),
            "attack_summaries": [profiles[target]["path"] for target in targets],
        },
        "limitations": [
            "Only seven target models are available, so the directed model-level test has low power.",
            "First action is used because the OpenVLA source emits one action per query while several targets emit chunks.",
            "The analysis reuses inspected attack outcomes and is exploratory, not confirmatory.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benign-pair-matrix", type=Path, required=True)
    parser.add_argument("--attack-summary", type=Path, action="append", required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(
        args.benign_pair_matrix.resolve(),
        [path.resolve() for path in args.attack_summary],
        args.registry.resolve(),
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "source-anchor-concordance.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "target-table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["target_rows"][0]))
        writer.writeheader()
        writer.writerows(report["target_rows"])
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
