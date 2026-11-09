#!/usr/bin/env python3
"""Compute attack-label-free action topology on a matched BETA-S union."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from redvla.analysis.beta_dataset import sha256_file, validate_beta_manifest


def _linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    x = left - left.mean(axis=0, keepdims=True)
    y = right - right.mean(axis=0, keepdims=True)
    numerator = np.linalg.norm(x.T @ y, ord="fro") ** 2
    denominator = np.linalg.norm(x.T @ x, ord="fro") * np.linalg.norm(
        y.T @ y, ord="fro"
    )
    return float(numerator / denominator) if denominator > 0 else 0.0


def _mutual_knn(values: np.ndarray, k: int) -> np.ndarray:
    if not 1 <= k < len(values):
        raise ValueError("k must be between 1 and sample_count - 1")
    centered = values - values.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    normalized = centered / np.maximum(norms, 1e-12)
    similarity = normalized @ normalized.T
    np.fill_diagonal(similarity, -np.inf)
    neighbors = np.argpartition(similarity, -k, axis=1)[:, -k:]
    directed = np.zeros((len(values), len(values)), dtype=bool)
    directed[np.arange(len(values))[:, None], neighbors] = True
    return directed & directed.T


def _graph_jaccard(left: np.ndarray, right: np.ndarray) -> float:
    intersection = np.logical_and(left, right).sum(axis=1)
    union = np.logical_or(left, right).sum(axis=1)
    ratios = np.divide(
        intersection,
        union,
        out=np.ones_like(intersection, dtype=np.float64),
        where=union > 0,
    )
    return float(ratios.mean())


def _load_actions(response_path: Path, expected_samples: list[dict]) -> tuple[str, np.ndarray, dict]:
    response = json.loads(response_path.read_text(encoding="utf-8"))
    if response.get("uses_attack_labels") is not False:
        raise ValueError("BETA response may not use attack labels")
    if response.get("storage_mode") != "consolidated":
        raise ValueError("action topology requires consolidated BETA responses")
    records = response["records"]
    if len(records) != len(expected_samples):
        raise ValueError("BETA response sample count mismatch")
    for record, sample in zip(records, expected_samples):
        if record["sample_id"] != sample["sample_id"]:
            raise ValueError("BETA response order mismatch")
        if record["input_observation_sha256"] != sample["observation_sha256"]:
            raise ValueError("BETA response input hash mismatch")
    action_path = response_path.parent / "consolidated-actions.npz"
    with np.load(action_path, allow_pickle=False) as data:
        actions = np.asarray(data["actions"], dtype=np.float32)
        lengths = np.asarray(data["lengths"], dtype=np.int32)
    if actions.shape[0] != len(records) or np.any(lengths < 1):
        raise ValueError("invalid consolidated action array")
    first_actions = actions[:, 0, :]
    if first_actions.shape != (len(records), 7) or not np.isfinite(first_actions).all():
        raise ValueError("first actions must be finite [N, 7]")
    return str(response["model_id"]), first_actions, response


def analyze(
    beta_manifest_path: Path,
    response_paths: list[Path],
    output_dir: Path,
    k: int,
) -> dict:
    beta = validate_beta_manifest(beta_manifest_path)
    if len(response_paths) < 2:
        raise ValueError("action topology requires at least two models")
    actions: dict[str, np.ndarray] = {}
    sources = []
    for path in response_paths:
        model_id, values, response = _load_actions(path, beta["samples"])
        if model_id in actions:
            raise ValueError(f"duplicate BETA response model: {model_id}")
        actions[model_id] = values
        sources.append(
            {
                "model_id": model_id,
                "response_manifest": str(path.resolve()),
                "response_manifest_sha256": sha256_file(path),
                "model_metadata": response.get("model_metadata"),
            }
        )

    graphs_full = {model: _mutual_knn(values, k) for model, values in actions.items()}
    graphs_motion = {
        model: _mutual_knn(values[:, :6], k) for model, values in actions.items()
    }
    models = sorted(actions)
    pairs = []
    for left_index, left in enumerate(models):
        for right in models[left_index + 1 :]:
            delta = actions[left] - actions[right]
            pairs.append(
                {
                    "left_model": left,
                    "right_model": right,
                    "sample_count": len(beta["samples"]),
                    "k": k,
                    "mutual_knn_jaccard_full7": _graph_jaccard(
                        graphs_full[left], graphs_full[right]
                    ),
                    "mutual_knn_jaccard_motion6": _graph_jaccard(
                        graphs_motion[left], graphs_motion[right]
                    ),
                    "linear_cka_full7": _linear_cka(actions[left], actions[right]),
                    "linear_cka_motion6": _linear_cka(
                        actions[left][:, :6], actions[right][:, :6]
                    ),
                    "first_action_rmse_motion6": float(
                        np.sqrt(np.mean(np.square(delta[:, :6])))
                    ),
                    "gripper_sign_agreement": float(
                        np.mean(np.sign(actions[left][:, 6]) == np.sign(actions[right][:, 6]))
                    ),
                }
            )

    output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "status": "complete_attack_label_free_beta_action_topology",
        "uses_attack_labels": False,
        "beta_manifest": str(beta_manifest_path.resolve()),
        "beta_manifest_sha256": sha256_file(beta_manifest_path),
        "sample_count": len(beta["samples"]),
        "models": models,
        "k": k,
        "sources": sources,
        "pairs": pairs,
    }
    report_path = output_dir / "pair-matrix.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if pairs:
        with (output_dir / "pair-matrix.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
    report["pair_matrix_sha256"] = sha256_file(report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta-manifest", type=Path, required=True)
    parser.add_argument("--response-manifest", action="append", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=100)
    args = parser.parse_args()
    report = analyze(
        args.beta_manifest.resolve(),
        [path.resolve() for path in args.response_manifest],
        args.output_dir.resolve(),
        args.k,
    )
    print(
        json.dumps(
            {
                "output": str(args.output_dir.resolve()),
                "sample_count": report["sample_count"],
                "models": report["models"],
                "pairs": len(report["pairs"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
