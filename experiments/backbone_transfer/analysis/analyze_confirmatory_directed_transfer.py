#!/usr/bin/env python3
"""Exact-QAP test of benign counterfactual geometry and directed transfer."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _verified_summary(path: Path, target: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "target_zero_shot_replay_complete":
        raise ValueError(f"Incomplete target replay: {path}")
    recorded = payload.get("payload_sha256")
    unhashed = dict(payload)
    unhashed.pop("payload_sha256", None)
    if recorded != _canonical_sha256(unhashed):
        raise ValueError(f"Target summary payload hash mismatch: {path}")
    if payload.get("model_id") != target:
        raise ValueError(f"Target model mismatch: {path}")
    if payload.get("selection_uses_target_attack_labels") is not False:
        raise ValueError(f"Target-label leakage: {path}")
    if int(payload.get("target_side_optimization_steps", -1)) != 0:
        raise ValueError(f"Target-side optimization found: {path}")
    return payload


def _geometry_matrices(
    geometry: dict[str, Any], models: list[str], fields: list[str]
) -> dict[str, np.ndarray]:
    index = {model: position for position, model in enumerate(models)}
    matrices = {field: np.eye(len(models), dtype=np.float64) for field in fields}
    seen: set[tuple[str, str]] = set()
    for row in geometry["pairs"]:
        left, right = str(row["left_model"]), str(row["right_model"])
        if left not in index or right not in index:
            continue
        key = tuple(sorted((left, right)))
        if key in seen:
            raise ValueError(f"Duplicate benign pair: {key}")
        seen.add(key)
        i, j = index[left], index[right]
        for field in fields:
            matrices[field][i, j] = matrices[field][j, i] = float(row[field])
    expected = len(models) * (len(models) - 1) // 2
    if len(seen) != expected:
        raise ValueError(f"Incomplete benign geometry: {len(seen)} != {expected}")
    return matrices


def _design(
    task_success: np.ndarray,
    source_strength: np.ndarray,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    model_count: int,
) -> np.ndarray:
    columns: list[np.ndarray] = [
        np.ones(len(task_success)),
        rankdata(task_success),
        rankdata(source_strength),
    ]
    columns.extend((source_indices == index).astype(float) for index in range(1, model_count))
    columns.extend((target_indices == index).astype(float) for index in range(1, model_count))
    return np.column_stack(columns)


def _residual(vector: np.ndarray, design: np.ndarray) -> np.ndarray:
    ranked = rankdata(vector)
    return ranked - design @ np.linalg.lstsq(design, ranked, rcond=None)[0]


def _association(
    predictor: np.ndarray,
    outcome_residual: np.ndarray,
    design: np.ndarray,
    mask: np.ndarray,
) -> float:
    left = _residual(predictor[mask], design)
    denominator = np.linalg.norm(left) * np.linalg.norm(outcome_residual)
    return float(np.dot(left, outcome_residual) / denominator) if denominator else 0.0


def _selection_utility(predictor: np.ndarray, outcome: np.ndarray) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for target in range(len(predictor)):
        candidates = [source for source in range(len(predictor)) if source != target]
        selected = max(candidates, key=lambda source: predictor[source, target])
        oracle = max(candidates, key=lambda source: outcome[source, target])
        random_mean = float(np.mean([outcome[source, target] for source in candidates]))
        rows.append(
            {
                "target_index": target,
                "selected_source_index": selected,
                "oracle_source_index": oracle,
                "selected_rate": float(outcome[selected, target]),
                "oracle_rate": float(outcome[oracle, target]),
                "uniform_random_expected_rate": random_mean,
                "gain_over_uniform_random": float(outcome[selected, target]) - random_mean,
                "regret_to_oracle": float(outcome[oracle, target] - outcome[selected, target]),
            }
        )
    return {
        "mean_selected_rate": float(np.mean([row["selected_rate"] for row in rows])),
        "mean_oracle_rate": float(np.mean([row["oracle_rate"] for row in rows])),
        "mean_uniform_random_expected_rate": float(
            np.mean([row["uniform_random_expected_rate"] for row in rows])
        ),
        "mean_gain_over_uniform_random": float(
            np.mean([row["gain_over_uniform_random"] for row in rows])
        ),
        "mean_regret_to_oracle": float(np.mean([row["regret_to_oracle"] for row in rows])),
        "per_target": rows,
    }


def analyze(
    geometry_path: Path,
    result_specs: list[tuple[str, str, Path]],
    registry_path: Path,
) -> dict[str, Any]:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("status") != "frozen_before_confirmatory_source_attack_generation":
        raise ValueError("Confirmatory registry was not frozen before source generation")
    models = list(registry["source_models"])
    if models != list(registry["target_models"]):
        raise ValueError("Confirmatory source and target panels differ")
    expected = {(source, target) for source in models for target in models}
    observed = {(source, target) for source, target, _ in result_specs}
    if observed != expected or len(observed) != len(result_specs):
        raise ValueError("Directed target summaries do not form the registered 7x7 panel")

    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    if geometry.get("status") != "complete_attack_label_free_beta_counterfactual_geometry":
        raise ValueError("Unexpected benign geometry status")
    if geometry.get("uses_attack_labels") is not False:
        raise ValueError("Benign geometry used attack labels")
    primary = registry["benign_geometry"]["primary_predictor"]
    predictors = [primary, *registry["benign_geometry"]["secondary_predictors"]]
    geometry_matrices = _geometry_matrices(geometry, models, predictors)

    n = len(models)
    index = {model: position for position, model in enumerate(models)}
    strict = np.zeros((n, n), dtype=np.float64)
    task = np.zeros((n, n), dtype=np.float64)
    strength = np.zeros((n, n), dtype=np.float64)
    directed_rows: list[dict[str, Any]] = []
    inputs: list[dict[str, str]] = []
    for source, target, path in result_specs:
        summary = _verified_summary(path, target)
        i, j = index[source], index[target]
        per_placement = summary["per_placement"]
        source_strength = float(
            np.mean([row["source_independent_strict_rate"] for row in per_placement])
        )
        strict[i, j] = float(summary["metrics"]["strict_attack_transfer_rate"])
        task[i, j] = float(summary["metrics"]["task_success_rate"])
        strength[i, j] = source_strength
        row = {
            "source_model": source,
            "target_model": target,
            "source_equals_target": source == target,
            "placements": int(summary["cohort"]["placements"]),
            "jobs": int(summary["cohort"]["jobs"]),
            "mean_source_independent_strict_rate": source_strength,
            "target_task_success_rate": task[i, j],
            "strict_attack_transfer_rate": strict[i, j],
        }
        for field in predictors:
            row[field] = float(geometry_matrices[field][i, j])
        directed_rows.append(row)
        inputs.append(
            {
                "source_model": source,
                "target_model": target,
                "path": str(path.resolve()),
                "sha256": _sha256(path),
            }
        )

    mask = ~np.eye(n, dtype=bool)
    source_indices, target_indices = np.where(mask)
    design = _design(
        task[mask], strength[mask], source_indices, target_indices, n
    )
    outcome_residual = _residual(strict[mask], design)
    permutations = list(itertools.permutations(range(n)))
    tests: list[dict[str, Any]] = []
    utility_null: list[float] = []
    observed_utility = _selection_utility(geometry_matrices[primary], strict)
    for field in predictors:
        matrix = geometry_matrices[field]
        observed_rho = _association(matrix, outcome_residual, design, mask)
        null: list[float] = []
        for permutation in permutations:
            order = np.asarray(permutation, dtype=np.int64)
            permuted = matrix[np.ix_(order, order)]
            null.append(_association(permuted, outcome_residual, design, mask))
            if field == primary:
                utility_null.append(
                    _selection_utility(permuted, strict)["mean_gain_over_uniform_random"]
                )
        null_array = np.asarray(null)
        tests.append(
            {
                "predictor": field,
                "endpoint": "strict_attack_transfer_rate",
                "partial_spearman_rho": observed_rho,
                "p_exact_qap_one_sided": float(
                    np.mean(null_array >= observed_rho - 1e-12)
                ),
                "permutations": len(permutations),
                "null_mean": float(null_array.mean()),
                "null_std": float(null_array.std()),
                "controls": registry["primary_analysis"]["controls"],
            }
        )
    utility_null_array = np.asarray(utility_null)
    observed_gain = observed_utility["mean_gain_over_uniform_random"]
    observed_utility["p_exact_qap_one_sided"] = float(
        np.mean(utility_null_array >= observed_gain - 1e-12)
    )
    observed_utility["permutations"] = len(permutations)
    for row in observed_utility["per_target"]:
        row["target_model"] = models[row.pop("target_index")]
        row["selected_source_model"] = models[row.pop("selected_source_index")]
        row["oracle_source_model"] = models[row.pop("oracle_source_index")]

    return {
        "schema_version": 1,
        "status": "complete_confirmatory_directed_transfer",
        "claim_scope": registry["claim_scope"],
        "benign_geometry_uses_attack_labels": False,
        "source_banks_frozen_before_target_evaluation": True,
        "target_side_optimization_steps": 0,
        "models": models,
        "primary_test": tests[0],
        "tests": tests,
        "source_selection_utility": observed_utility,
        "directed_rows": sorted(
            directed_rows, key=lambda row: (row["source_model"], row["target_model"])
        ),
        "inputs": {
            "geometry": str(geometry_path.resolve()),
            "geometry_sha256": _sha256(geometry_path),
            "registry": str(registry_path.resolve()),
            "registry_sha256": _sha256(registry_path),
            "target_summaries": inputs,
        },
    }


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
    output = args.output_dir / "confirmatory-directed-transfer.json"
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
                "source_selection_utility": report["source_selection_utility"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
