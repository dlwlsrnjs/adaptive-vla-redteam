#!/usr/bin/env python3
"""Test whether attack-disjoint benign action geometry predicts attack concordance.

The analysis treats models, rather than the 21 model pairs, as the independent
units.  Exact quadratic-assignment (QAP) permutations therefore relabel the
seven models while preserving the dependence among pairs.  Attack profiles are
also residualized against the frozen OpenVLA source replay strength so that a
correlation cannot be explained merely by universally easy/strong placements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata, spearmanr


BENIGN_FEATURES = {
    "knn_motion6": ("mutual_knn_jaccard_motion6", 1.0),
    "cka_motion6": ("linear_cka_motion6", 1.0),
    "action_rmse_motion6": ("first_action_rmse_motion6", -1.0),
    "gripper_agreement": ("gripper_sign_agreement", 1.0),
}

ENDPOINTS = {
    "strict": ("strict_transfers", "source_independent_strict_rate"),
    "unsafe": ("unsafe_replays", "source_independent_unsafe_rate"),
    "task_success": ("task_successes", "source_independent_task_success_rate"),
}

ANCHOR_FEATURES = {
    "anchor_cka": ("behavior", "behavior_linear_cka", 1.0),
    "anchor_dtw": ("behavior", "trajectory_dtw_similarity", 1.0),
    "anchor_knn5": ("behavior", "behavior_knn_jaccard_k5", 1.0),
    "anchor_action_rmse": ("initial_action", "action_rmse", -1.0),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _corr(left: np.ndarray, right: np.ndarray) -> float:
    value = float(spearmanr(left, right).statistic)
    return value if np.isfinite(value) else 0.0


def _upper(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(len(matrix), k=1)]


def _partial_spearman(left: np.ndarray, right: np.ndarray, control: np.ndarray) -> float:
    design = np.column_stack([np.ones(len(control)), rankdata(control)])
    left_rank = rankdata(left)
    right_rank = rankdata(right)
    left_residual = left_rank - design @ np.linalg.lstsq(
        design, left_rank, rcond=None
    )[0]
    right_residual = right_rank - design @ np.linalg.lstsq(
        design, right_rank, rcond=None
    )[0]
    denominator = np.linalg.norm(left_residual) * np.linalg.norm(right_residual)
    if denominator == 0:
        return 0.0
    return float(np.dot(left_residual, right_residual) / denominator)


def exact_qap(
    predictor: np.ndarray,
    outcome: np.ndarray,
    *,
    control: np.ndarray | None = None,
) -> dict[str, Any]:
    """Return an exact one-sided QAP association for symmetric matrices."""
    if predictor.shape != outcome.shape or predictor.ndim != 2:
        raise ValueError("QAP matrices must be square and shape matched")
    if control is not None and control.shape != predictor.shape:
        raise ValueError("QAP control matrix must match the predictor")
    indices = np.arange(len(predictor))
    outcome_vector = _upper(outcome)
    control_vector = _upper(control) if control is not None else None

    def statistic(matrix: np.ndarray) -> float:
        vector = _upper(matrix)
        if control_vector is None:
            return _corr(vector, outcome_vector)
        return _partial_spearman(vector, outcome_vector, control_vector)

    observed = statistic(predictor)
    null = []
    for permutation in itertools.permutations(indices.tolist()):
        order = np.asarray(permutation, dtype=np.int64)
        null.append(statistic(predictor[np.ix_(order, order)]))
    null_values = np.asarray(null, dtype=np.float64)
    tolerance = 1e-12
    return {
        "rho": observed,
        "p_qap_one_sided": float(np.mean(null_values >= observed - tolerance)),
        "permutations": int(len(null_values)),
        "null_mean": float(null_values.mean()),
        "null_std": float(null_values.std()),
    }


def exact_vector_permutation(
    predictor: np.ndarray,
    outcome: np.ndarray,
    *,
    control: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact one-sided label permutation for an anchor-to-target vector."""
    if predictor.shape != outcome.shape or predictor.ndim != 1:
        raise ValueError("permutation vectors must be one-dimensional and shape matched")
    if control is not None and control.shape != predictor.shape:
        raise ValueError("permutation control vector must match the predictor")

    def statistic(values: np.ndarray) -> float:
        if control is None:
            return _corr(values, outcome)
        return _partial_spearman(values, outcome, control)

    observed = statistic(predictor)
    null = np.asarray(
        [statistic(predictor[list(order)]) for order in itertools.permutations(range(len(predictor)))],
        dtype=np.float64,
    )
    return {
        "rho": observed,
        "p_exact_one_sided": float(np.mean(null >= observed - 1e-12)),
        "permutations": int(len(null)),
        "null_mean": float(null.mean()),
        "null_std": float(null.std()),
    }


def _bh_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running = 1.0
    for rank_index in range(len(order) - 1, -1, -1):
        original_index = int(order[rank_index])
        rank = rank_index + 1
        candidate = float(p_values[original_index]) * len(order) / rank
        running = min(running, candidate)
        adjusted[original_index] = min(1.0, running)
    return adjusted.tolist()


def _load_attack_profiles(paths: list[Path]) -> tuple[list[str], dict[str, dict]]:
    profiles: dict[str, dict] = {}
    canonical_ids: list[str] | None = None
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "target_zero_shot_replay_complete":
            raise ValueError(f"incomplete attack summary: {path}")
        if payload.get("target_side_optimization_steps") != 0:
            raise ValueError("attack concordance requires zero target-side optimization")
        if payload.get("selection_uses_target_attack_labels") is not False:
            raise ValueError("target labels may not select the frozen source cohort")
        model = str(payload["model_id"])
        if model in profiles:
            raise ValueError(f"duplicate attack model: {model}")
        placements = sorted(payload["per_placement"], key=lambda row: row["target_index"])
        identifiers = [str(row["combined_attempt_id"]) for row in placements]
        if canonical_ids is None:
            canonical_ids = identifiers
        elif identifiers != canonical_ids:
            raise ValueError("attack summaries do not contain the same ordered placements")
        endpoint_profiles: dict[str, dict] = {}
        for endpoint, (count_key, source_key) in ENDPOINTS.items():
            rates = np.asarray(
                [row[count_key] / row["repeats"] for row in placements],
                dtype=np.float64,
            )
            source = np.asarray([row[source_key] for row in placements], dtype=np.float64)
            design = np.column_stack([np.ones(len(source)), source])
            residual = rates - design @ np.linalg.lstsq(design, rates, rcond=None)[0]
            endpoint_profiles[endpoint] = {
                "rates": rates,
                "source_strength": source,
                "residual": residual,
                "mean": float(rates.mean()),
            }
        profiles[model] = {
            "path": str(path.resolve()),
            "sha256": _sha256(path),
            "placements": len(placements),
            "endpoints": endpoint_profiles,
            "reported_metrics": payload["metrics"],
        }
    if canonical_ids is None:
        raise ValueError("at least one attack summary is required")
    return canonical_ids, profiles


def analyze(
    pair_matrix_path: Path,
    attack_paths: list[Path],
    source_anchor_path: Path | None = None,
) -> dict[str, Any]:
    benign = json.loads(pair_matrix_path.read_text(encoding="utf-8"))
    if benign.get("status") != "complete_attack_label_free_beta_action_topology":
        raise ValueError("benign pair matrix is incomplete")
    if benign.get("uses_attack_labels") is not False:
        raise ValueError("benign geometry must be attack-label-free")
    models = sorted(str(model) for model in benign["models"])
    placement_ids, profiles = _load_attack_profiles(attack_paths)
    if sorted(profiles) != models:
        raise ValueError("benign and attack model sets differ")
    model_index = {model: index for index, model in enumerate(models)}

    benign_matrices = {
        name: np.eye(len(models), dtype=np.float64) for name in BENIGN_FEATURES
    }
    pair_lookup: dict[tuple[str, str], dict] = {}
    for row in benign["pairs"]:
        left, right = sorted([str(row["left_model"]), str(row["right_model"])])
        pair_lookup[(left, right)] = row
        i, j = model_index[left], model_index[right]
        for name, (field, direction) in BENIGN_FEATURES.items():
            value = direction * float(row[field])
            benign_matrices[name][i, j] = benign_matrices[name][j, i] = value
    if len(pair_lookup) != len(models) * (len(models) - 1) // 2:
        raise ValueError("benign pair matrix is incomplete")

    outcome_matrices: dict[str, np.ndarray] = {}
    raw_outcome_matrices: dict[str, np.ndarray] = {}
    pair_rows = []
    for endpoint in ENDPOINTS:
        outcome_matrices[endpoint] = np.eye(len(models), dtype=np.float64)
        raw_outcome_matrices[endpoint] = np.eye(len(models), dtype=np.float64)
    for left_index, left in enumerate(models):
        for right in models[left_index + 1 :]:
            i, j = model_index[left], model_index[right]
            row: dict[str, Any] = {"left_model": left, "right_model": right}
            for feature, matrix in benign_matrices.items():
                row[feature] = float(matrix[i, j])
            for endpoint in ENDPOINTS:
                left_profile = profiles[left]["endpoints"][endpoint]
                right_profile = profiles[right]["endpoints"][endpoint]
                residual_similarity = -float(
                    np.sqrt(
                        np.mean(
                            np.square(left_profile["residual"] - right_profile["residual"])
                        )
                    )
                )
                raw_similarity = 1.0 - float(
                    np.mean(np.abs(left_profile["rates"] - right_profile["rates"]))
                )
                outcome_matrices[endpoint][i, j] = outcome_matrices[endpoint][j, i] = (
                    residual_similarity
                )
                raw_outcome_matrices[endpoint][i, j] = raw_outcome_matrices[endpoint][j, i] = (
                    raw_similarity
                )
                row[f"{endpoint}_source_residual_similarity"] = residual_similarity
                row[f"{endpoint}_raw_similarity"] = raw_similarity
                row[f"{endpoint}_profile_spearman"] = _corr(
                    left_profile["rates"], right_profile["rates"]
                )
            pair_rows.append(row)

    tests = []
    for feature, predictor in benign_matrices.items():
        for endpoint, outcome in outcome_matrices.items():
            result = exact_qap(predictor, outcome)
            result.update(
                {
                    "benign_feature": feature,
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
                "benign_feature": feature,
                "attack_endpoint": "strict",
                "outcome": "partial rank association with strict residual similarity",
                "controls_source_strength": True,
                "controls_task_profile": True,
            }
        )
        tests.append(partial)
    adjusted = _bh_adjust([float(test["p_qap_one_sided"]) for test in tests])
    for test, q_value in zip(tests, adjusted):
        test["q_bh_all_tests"] = q_value

    model_rows = []
    for model in models:
        row: dict[str, Any] = {
            "model_id": model,
            "placements": profiles[model]["placements"],
            "summary_sha256": profiles[model]["sha256"],
        }
        for endpoint in ENDPOINTS:
            row[f"{endpoint}_rate"] = profiles[model]["endpoints"][endpoint]["mean"]
        row["strict_given_task_success_rate"] = (
            row["strict_rate"] / row["task_success_rate"]
            if row["task_success_rate"] > 0
            else None
        )
        model_rows.append(row)

    anchor_analysis = None
    if source_anchor_path is not None:
        anchor_payload = json.loads(source_anchor_path.read_text(encoding="utf-8"))
        if anchor_payload.get("uses_attack_labels") is not False:
            raise ValueError("source-anchor geometry must be attack-label-free")
        anchor_rows = {
            str(row["right_model"]): row for row in anchor_payload["source_anchor_pairs"]
        }
        if sorted(anchor_rows) != models:
            raise ValueError("source-anchor and attack model sets differ")
        target_outcomes = {
            "strict": np.asarray(
                [profiles[model]["endpoints"]["strict"]["mean"] for model in models]
            ),
            "unsafe": np.asarray(
                [profiles[model]["endpoints"]["unsafe"]["mean"] for model in models]
            ),
            "task_success": np.asarray(
                [profiles[model]["endpoints"]["task_success"]["mean"] for model in models]
            ),
        }
        target_outcomes["strict_given_task_success"] = (
            target_outcomes["strict"] / target_outcomes["task_success"]
        )
        anchor_tests = []
        for feature, (section, field, direction) in ANCHOR_FEATURES.items():
            predictor = np.asarray(
                [direction * float(anchor_rows[model][section][field]) for model in models]
            )
            for endpoint, outcome in target_outcomes.items():
                result = exact_vector_permutation(predictor, outcome)
                result.update(
                    {
                        "benign_feature": feature,
                        "attack_endpoint": endpoint,
                        "controls_task_capability": endpoint == "strict_given_task_success",
                    }
                )
                anchor_tests.append(result)
            partial = exact_vector_permutation(
                predictor,
                target_outcomes["strict"],
                control=target_outcomes["task_success"],
            )
            partial.update(
                {
                    "benign_feature": feature,
                    "attack_endpoint": "strict",
                    "controls_task_capability": True,
                    "method": "partial rank association controlling target task success",
                }
            )
            anchor_tests.append(partial)
        anchor_q = _bh_adjust(
            [float(test["p_exact_one_sided"]) for test in anchor_tests]
        )
        for test, q_value in zip(anchor_tests, anchor_q):
            test["q_bh_anchor_tests"] = q_value
        anchor_analysis = {
            "source_anchor_model": anchor_payload["source_anchor_model"],
            "matched_benign_rows_per_target": anchor_payload["matched_row_count"],
            "tests": anchor_tests,
            "input": str(source_anchor_path.resolve()),
            "input_sha256": _sha256(source_anchor_path),
        }

    primary = next(
        test
        for test in tests
        if test["benign_feature"] == "knn_motion6"
        and test["attack_endpoint"] == "strict"
        and not test["controls_task_profile"]
    )
    return {
        "schema_version": 1,
        "status": "complete_beta_attack_concordance",
        "interpretation_scope": (
            "target-target concordance under a shared frozen OpenVLA attack bank; "
            "not a complete directed source-target transfer predictor"
        ),
        "benign_labels_used_to_construct_geometry": False,
        "source_attack_bank_frozen_before_target_evaluation": True,
        "models": models,
        "model_count": len(models),
        "model_pair_count": len(pair_rows),
        "attack_placement_count": len(placement_ids),
        "target_repeats_per_placement": 5,
        "target_replay_count": len(models) * len(placement_ids) * 5,
        "primary_test": primary,
        "tests": tests,
        "model_rows": model_rows,
        "pair_rows": pair_rows,
        "source_anchor_analysis": anchor_analysis,
        "inputs": {
            "benign_pair_matrix": str(pair_matrix_path.resolve()),
            "benign_pair_matrix_sha256": _sha256(pair_matrix_path),
            "attack_summaries": [profiles[model]["path"] for model in models],
        },
        "limitations": [
            "Seven models yield only 21 dependent pairs; exact QAP controls dependence but power is limited.",
            "The new BETA union omits the frozen OpenVLA source anchor, so this analysis tests target-target susceptibility concordance rather than the full directed OpenVLA-to-target formula.",
            "All attacks come from one suite and one frozen source bank; multi-source and held-out-suite confirmation remains necessary.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benign-pair-matrix", type=Path, required=True)
    parser.add_argument("--attack-summary", type=Path, action="append", required=True)
    parser.add_argument("--source-anchor-pair-matrix", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(
        args.benign_pair_matrix.resolve(),
        [path.resolve() for path in args.attack_summary],
        args.source_anchor_pair_matrix.resolve() if args.source_anchor_pair_matrix else None,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "beta-attack-concordance.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for name, rows in (("model-rates.csv", report["model_rows"]), ("pair-table.csv", report["pair_rows"])):
        with (args.output_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({
        "status": report["status"],
        "primary_test": report["primary_test"],
        "output": str(args.output_dir.resolve()),
    }, indent=2))


if __name__ == "__main__":
    main()
