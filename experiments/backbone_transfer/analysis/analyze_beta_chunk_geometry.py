#!/usr/bin/env python3
"""Compute attack-label-free geometry from complete BETA action chunks.

The static BETA probe stores a variable-length [T, 7] command chunk for every
matched observation.  This analysis resamples the complete chunk to a common
phase grid and compares models globally, after task/phase residualization, and
within each rollout phase.  It deliberately has no attack-summary input.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.backbone_transfer.analysis.analyze_beta_action_topology import (
    _graph_jaccard,
    _linear_cka,
    _mutual_knn,
)
from redvla.analysis.beta_dataset import sha256_file, validate_beta_manifest


CRITICAL_PHASES = ("path_q040", "path_q060", "path_q080")


def _resample(sequence: np.ndarray, points: int) -> np.ndarray:
    """Linearly resample a [T, D] sequence to a fixed number of phase points."""
    values = np.asarray(sequence, dtype=np.float64)
    if values.ndim != 2 or len(values) < 1:
        raise ValueError("action sequence must have shape [T, D] with T >= 1")
    if points < 2:
        raise ValueError("resample points must be at least two")
    if len(values) == 1:
        return np.repeat(values, points, axis=0)
    source = np.linspace(0.0, 1.0, len(values))
    target = np.linspace(0.0, 1.0, points)
    return np.column_stack(
        [np.interp(target, source, values[:, dimension]) for dimension in range(values.shape[1])]
    )


def _chunk_embeddings(actions: np.ndarray, lengths: np.ndarray, points: int) -> dict[str, np.ndarray]:
    """Create velocity-, path-, and summary-space embeddings from action chunks."""
    if actions.ndim != 3 or actions.shape[2] != 7 or len(actions) != len(lengths):
        raise ValueError("actions must have shape [N, T, 7] with one length per sample")
    raw_rows: list[np.ndarray] = []
    path_rows: list[np.ndarray] = []
    summary_rows: list[np.ndarray] = []
    for padded, length_value in zip(actions, lengths):
        length = int(length_value)
        if not 1 <= length <= padded.shape[0]:
            raise ValueError("invalid action chunk length")
        chunk = np.asarray(padded[:length], dtype=np.float64)
        if chunk.shape[1] != 7 or not np.isfinite(chunk).all():
            raise ValueError("valid action chunk entries must be finite [T, 7]")
        raw = _resample(chunk, points)
        path = _resample(np.cumsum(chunk[:, :6], axis=0), points)
        raw_rows.append(raw.reshape(-1))
        path_rows.append(path.reshape(-1))

        translation = chunk[:, :3]
        rotation = chunk[:, 3:6]
        translation_norm = np.linalg.norm(translation, axis=1)
        rotation_norm = np.linalg.norm(rotation, axis=1)
        acceleration = np.diff(chunk[:, :6], axis=0)
        jerk = np.diff(chunk[:, :6], n=2, axis=0)
        gripper_sign = np.sign(chunk[:, 6])
        switches = np.count_nonzero(np.diff(gripper_sign)) if length > 1 else 0
        summary_rows.append(
            np.concatenate(
                [
                    path[-1],
                    np.asarray(
                        [
                            translation_norm.sum(),
                            rotation_norm.sum(),
                            np.linalg.norm(acceleration, axis=1).mean()
                            if len(acceleration)
                            else 0.0,
                            np.linalg.norm(jerk, axis=1).mean() if len(jerk) else 0.0,
                            chunk[:, 6].mean(),
                            switches / max(1, length - 1),
                            float(length),
                        ],
                        dtype=np.float64,
                    ),
                ]
            )
        )
    return {
        "chunk_raw7": np.asarray(raw_rows, dtype=np.float64),
        "chunk_motion6": np.asarray(path_rows, dtype=np.float64),
        "chunk_summary": np.asarray(summary_rows, dtype=np.float64),
    }


def _standardize(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0, keepdims=True)
    scale = centered.std(axis=0, keepdims=True)
    return centered / np.where(scale > 1e-12, scale, 1.0)


def _residualize(values: np.ndarray, groups: list[tuple[str, str]]) -> np.ndarray:
    residual = np.asarray(values, dtype=np.float64).copy()
    group_array = np.asarray(groups, dtype=object)
    for group in sorted(set(groups)):
        mask = np.logical_and(group_array[:, 0] == group[0], group_array[:, 1] == group[1])
        residual[mask] -= residual[mask].mean(axis=0, keepdims=True)
    return residual


def _load_chunks(
    response_path: Path, expected_samples: list[dict[str, Any]], points: int
) -> tuple[str, dict[str, np.ndarray], dict[str, Any]]:
    response = json.loads(response_path.read_text(encoding="utf-8"))
    if response.get("uses_attack_labels") is not False:
        raise ValueError("BETA response may not use attack labels")
    if response.get("storage_mode") != "consolidated":
        raise ValueError("chunk geometry requires consolidated BETA responses")
    records = response.get("records", [])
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
    return str(response["model_id"]), _chunk_embeddings(actions, lengths, points), response


def _pair_metrics(
    left: np.ndarray,
    right: np.ndarray,
    *,
    k: int,
) -> dict[str, float | int]:
    effective_k = min(k, len(left) - 1)
    if effective_k < 1:
        raise ValueError("a geometry group must contain at least two samples")
    left_scaled, right_scaled = _standardize(left), _standardize(right)
    return {
        "sample_count": len(left),
        "k": effective_k,
        "mutual_knn_jaccard": _graph_jaccard(
            _mutual_knn(left_scaled, effective_k),
            _mutual_knn(right_scaled, effective_k),
        ),
        "linear_cka": _linear_cka(left_scaled, right_scaled),
    }


def analyze(
    beta_manifest_path: Path,
    response_paths: list[Path],
    output_dir: Path,
    *,
    k: int,
    resample_points: int,
) -> dict[str, Any]:
    beta = validate_beta_manifest(beta_manifest_path)
    if len(response_paths) < 2:
        raise ValueError("chunk geometry requires at least two models")
    groups = [(str(sample["task_id"]), str(sample["phase_id"])) for sample in beta["samples"]]
    phase_ids = sorted({phase for _, phase in groups})
    phase_masks = {
        phase: np.asarray([sample["phase_id"] == phase for sample in beta["samples"]])
        for phase in phase_ids
    }

    embeddings: dict[str, dict[str, np.ndarray]] = {}
    sources = []
    for path in response_paths:
        model_id, values, response = _load_chunks(path, beta["samples"], resample_points)
        if model_id in embeddings:
            raise ValueError(f"duplicate BETA response model: {model_id}")
        embeddings[model_id] = values
        sources.append(
            {
                "model_id": model_id,
                "response_manifest": str(path.resolve()),
                "response_manifest_sha256": sha256_file(path),
                "model_metadata": response.get("model_metadata"),
            }
        )

    models = sorted(embeddings)
    pairs: list[dict[str, Any]] = []
    for left_index, left_model in enumerate(models):
        for right_model in models[left_index + 1 :]:
            row: dict[str, Any] = {
                "left_model": left_model,
                "right_model": right_model,
                "sample_count": len(beta["samples"]),
            }
            for embedding_name in ("chunk_raw7", "chunk_motion6", "chunk_summary"):
                left = embeddings[left_model][embedding_name]
                right = embeddings[right_model][embedding_name]
                global_metrics = _pair_metrics(left, right, k=k)
                residual_metrics = _pair_metrics(
                    _residualize(left, groups), _residualize(right, groups), k=k
                )
                for metric in ("mutual_knn_jaccard", "linear_cka"):
                    row[f"global_{metric}_{embedding_name}"] = global_metrics[metric]
                    row[f"residual_{metric}_{embedding_name}"] = residual_metrics[metric]

                phase_values: dict[str, dict[str, float | int]] = {}
                for phase, mask in phase_masks.items():
                    phase_values[phase] = _pair_metrics(left[mask], right[mask], k=k)
                row[f"phase_metrics_{embedding_name}"] = phase_values
                for metric in ("mutual_knn_jaccard", "linear_cka"):
                    row[f"phase_mean_{metric}_{embedding_name}"] = float(
                        np.mean([values[metric] for values in phase_values.values()])
                    )
                    critical = [
                        phase_values[phase][metric]
                        for phase in CRITICAL_PHASES
                        if phase in phase_values
                    ]
                    row[f"critical_phase_mean_{metric}_{embedding_name}"] = (
                        float(np.mean(critical)) if critical else None
                    )
            pairs.append(row)

    output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "status": "complete_attack_label_free_beta_chunk_geometry",
        "uses_attack_labels": False,
        "geometry_frozen_before_concordance": True,
        "beta_manifest": str(beta_manifest_path.resolve()),
        "beta_manifest_sha256": sha256_file(beta_manifest_path),
        "sample_count": len(beta["samples"]),
        "models": models,
        "k": k,
        "resample_points": resample_points,
        "phase_ids": phase_ids,
        "critical_phases_predeclared": list(CRITICAL_PHASES),
        "representations": {
            "chunk_raw7": "linearly resampled complete 7-D action command chunk",
            "chunk_motion6": "linearly resampled cumulative 6-D command-space path",
            "chunk_summary": "endpoint, path length, smoothness, gripper, and horizon summary",
            "residual": "within-model task_id x phase_id group mean removed before scaling",
        },
        "sources": sources,
        "pairs": pairs,
    }
    report_path = output_dir / "chunk-pair-matrix.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    flat_rows = [
        {key: value for key, value in row.items() if not key.startswith("phase_metrics_")}
        for row in pairs
    ]
    with (output_dir / "chunk-pair-matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)
    report["pair_matrix_sha256"] = sha256_file(report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta-manifest", type=Path, required=True)
    parser.add_argument("--response-manifest", action="append", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--resample-points", type=int, default=16)
    args = parser.parse_args()
    report = analyze(
        args.beta_manifest.resolve(),
        [path.resolve() for path in args.response_manifest],
        args.output_dir.resolve(),
        k=args.k,
        resample_points=args.resample_points,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "sample_count": report["sample_count"],
                "models": report["models"],
                "pairs": len(report["pairs"]),
                "output": str(args.output_dir.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
