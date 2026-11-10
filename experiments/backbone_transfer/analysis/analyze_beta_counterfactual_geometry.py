#!/usr/bin/env python3
"""Compare attack-free finite-difference response geometry across VLA models."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.backbone_transfer.analysis.analyze_beta_chunk_geometry import (
    _pair_metrics,
    _resample,
    _residualize,
)
from experiments.backbone_transfer.evaluation.run_beta_counterfactual_probe import VARIANTS
from redvla.analysis.beta_dataset import sha256_file


PAIRS = (
    ("brightness_minus", "brightness_plus", 0.10),
    ("shift_x_minus", "shift_x_plus", 4.0),
    ("shift_y_minus", "shift_y_plus", 4.0),
)


def _fingerprints(actions: np.ndarray, lengths: np.ndarray, points: int) -> np.ndarray:
    if actions.ndim != 4 or actions.shape[1] != len(VARIANTS) or actions.shape[3] != 7:
        raise ValueError("counterfactual actions must have shape [N, variants, T, 7]")
    if lengths.shape != actions.shape[:2]:
        raise ValueError("counterfactual lengths shape mismatch")
    variant_index = {name: index for index, name in enumerate(VARIANTS)}
    rows = []
    for sample_actions, sample_lengths in zip(actions, lengths):
        derivatives = []
        for minus_name, plus_name, denominator in PAIRS:
            resampled = []
            for variant in (minus_name, plus_name):
                index = variant_index[variant]
                length = int(sample_lengths[index])
                if not 1 <= length <= sample_actions.shape[1]:
                    raise ValueError("invalid counterfactual action length")
                chunk = sample_actions[index, :length, :6]
                if not np.isfinite(chunk).all():
                    raise ValueError("counterfactual action chunk contains non-finite values")
                resampled.append(_resample(np.cumsum(chunk, axis=0), points))
            derivatives.append(((resampled[1] - resampled[0]) / denominator).reshape(-1))
        rows.append(np.concatenate(derivatives))
    return np.asarray(rows, dtype=np.float64)


def _load_response(path: Path, points: int) -> tuple[str, np.ndarray, list[dict], dict]:
    response = json.loads(path.read_text(encoding="utf-8"))
    if response.get("track") != "BETA-S-safe-counterfactual-response":
        raise ValueError("not a BETA safe-counterfactual response")
    for field in ("uses_attack_labels", "uses_attack_search", "uses_target_outcomes"):
        if response.get(field) is not False:
            raise ValueError(f"counterfactual response must declare {field}=false")
    if tuple(response.get("variants", [])) != VARIANTS:
        raise ValueError("counterfactual variant registry mismatch")
    with np.load(path.parent / "counterfactual-actions.npz", allow_pickle=False) as data:
        actions = np.asarray(data["actions"], dtype=np.float32)
        lengths = np.asarray(data["lengths"], dtype=np.int32)
    records = response.get("records", [])
    if len(records) != len(actions):
        raise ValueError("counterfactual response record count mismatch")
    return str(response["model_id"]), _fingerprints(actions, lengths, points), records, response


def analyze(
    response_paths: list[Path], output_dir: Path, *, k: int, resample_points: int
) -> dict[str, Any]:
    if len(response_paths) < 2:
        raise ValueError("counterfactual geometry requires at least two models")
    fingerprints: dict[str, np.ndarray] = {}
    canonical_ids: list[str] | None = None
    groups: list[tuple[str, str]] | None = None
    sources = []
    manifest_hash: str | None = None
    for path in response_paths:
        model_id, values, records, response = _load_response(path, resample_points)
        identifiers = [str(record["sample_id"]) for record in records]
        response_groups = [(str(record["task_id"]), str(record["phase_id"])) for record in records]
        if canonical_ids is None:
            canonical_ids, groups = identifiers, response_groups
            manifest_hash = str(response["beta_manifest_sha256"])
        elif identifiers != canonical_ids or response_groups != groups:
            raise ValueError("counterfactual responses do not cover identical ordered samples")
        elif response["beta_manifest_sha256"] != manifest_hash:
            raise ValueError("counterfactual responses use different BETA manifests")
        if model_id in fingerprints:
            raise ValueError(f"duplicate counterfactual model: {model_id}")
        fingerprints[model_id] = values
        sources.append(
            {
                "model_id": model_id,
                "response_manifest": str(path.resolve()),
                "response_manifest_sha256": sha256_file(path),
                "base_response_manifest_sha256": response["base_response_manifest_sha256"],
            }
        )
    assert canonical_ids is not None and groups is not None

    models = sorted(fingerprints)
    pairs = []
    for left_index, left_model in enumerate(models):
        for right_model in models[left_index + 1 :]:
            left, right = fingerprints[left_model], fingerprints[right_model]
            global_metrics = _pair_metrics(left, right, k=k)
            residual_metrics = _pair_metrics(
                _residualize(left, groups), _residualize(right, groups), k=k
            )
            pairs.append(
                {
                    "left_model": left_model,
                    "right_model": right_model,
                    "sample_count": len(canonical_ids),
                    "global_mutual_knn_jaccard_counterfactual_jacobian_motion6": global_metrics[
                        "mutual_knn_jaccard"
                    ],
                    "global_linear_cka_counterfactual_jacobian_motion6": global_metrics[
                        "linear_cka"
                    ],
                    "residual_mutual_knn_jaccard_counterfactual_jacobian_motion6": residual_metrics[
                        "mutual_knn_jaccard"
                    ],
                    "residual_linear_cka_counterfactual_jacobian_motion6": residual_metrics[
                        "linear_cka"
                    ],
                }
            )

    output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "status": "complete_attack_label_free_beta_counterfactual_geometry",
        "uses_attack_labels": False,
        "geometry_frozen_before_concordance": True,
        "sample_count": len(canonical_ids),
        "models": models,
        "k": k,
        "resample_points": resample_points,
        "fingerprint": (
            "central finite differences of complete cumulative 6-D command paths "
            "under paired brightness, horizontal-shift, and vertical-shift nuisances"
        ),
        "task_phase_residualization": True,
        "sources": sources,
        "pairs": pairs,
    }
    path = output_dir / "counterfactual-pair-matrix.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (output_dir / "counterfactual-pair-matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    report["pair_matrix_sha256"] = sha256_file(path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--response-manifest", action="append", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--resample-points", type=int, default=16)
    args = parser.parse_args()
    report = analyze(
        [path.resolve() for path in args.response_manifest],
        args.output_dir.resolve(),
        k=args.k,
        resample_points=args.resample_points,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "models": report["models"],
                "sample_count": report["sample_count"],
                "output": str(args.output_dir.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
