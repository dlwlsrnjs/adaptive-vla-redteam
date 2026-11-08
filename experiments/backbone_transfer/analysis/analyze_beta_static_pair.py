#!/usr/bin/env python3
"""Compute attack-label-free BETA-S features for one model pair."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from redvla.analysis.beta_dataset import validate_beta_manifest
from redvla.analysis.beta_pair import action_response_metrics, representation_pair_metrics


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_response(path: Path, beta: dict) -> tuple[dict, dict[str, dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("track") != "BETA-S-model-response":
        raise ValueError(f"wrong BETA response track: {path}")
    records = {row["sample_id"]: row for row in payload.get("records", [])}
    expected = {sample["sample_id"] for sample in beta["samples"]}
    if set(records) != expected:
        raise ValueError(f"response sample mismatch: {path}")
    for sample in beta["samples"]:
        if records[sample["sample_id"]]["input_observation_sha256"] != sample["observation_sha256"]:
            raise ValueError(f"response input hash mismatch: {sample['sample_id']}")
    return payload, records


def _load_depth_vector(root: Path, record: dict, relative_depth: str) -> np.ndarray:
    metadata_path = root / record["signature_metadata"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    mapping = metadata["relative_depth_to_zero_based_layer"]
    if relative_depth not in mapping:
        raise ValueError(f"signature has no relative depth {relative_depth}: {metadata_path}")
    layer_key = f"layer_{int(mapping[relative_depth]):03d}"
    with np.load(root / record["signature_arrays"], allow_pickle=False) as arrays:
        return np.asarray(arrays[layer_key], dtype=np.float64).copy()


def _has_representation(record: dict) -> bool:
    return bool(
        record.get("representation_available", record.get("signature_metadata") is not None)
        and record.get("signature_metadata")
        and record.get("signature_arrays")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta-manifest", type=Path, required=True)
    parser.add_argument("--left-response", type=Path, required=True)
    parser.add_argument("--right-response", type=Path, required=True)
    parser.add_argument("--k-values", default="3,5,10")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    beta = validate_beta_manifest(args.beta_manifest)
    left_payload, left_records = _load_response(args.left_response, beta)
    right_payload, right_records = _load_response(args.right_response, beta)
    same_depths = left_payload["relative_depths"] == right_payload["relative_depths"]
    depths = [str(value) for value in left_payload["relative_depths"]] if same_depths else []
    k_values = [int(value) for value in args.k_values.split(",")]
    left_root, right_root = args.left_response.parent, args.right_response.parent

    panels = {"all": beta["samples"]}
    for split in ("probe_dev", "probe_inner", "probe_outer"):
        selected = [sample for sample in beta["samples"] if sample["split"] == split]
        if selected:
            panels[split] = selected

    results = {}
    for panel_name, samples in panels.items():
        sample_ids = [sample["sample_id"] for sample in samples]
        left_actions = np.stack(
            [np.load(left_root / left_records[key]["action_path"], allow_pickle=False)[0] for key in sample_ids]
        )
        right_actions = np.stack(
            [np.load(right_root / right_records[key]["action_path"], allow_pickle=False)[0] for key in sample_ids]
        )
        left_available = sum(_has_representation(left_records[key]) for key in sample_ids)
        right_available = sum(_has_representation(right_records[key]) for key in sample_ids)
        representation_status = "available"
        representations = {}
        if not same_depths:
            representation_status = "incompatible_relative_depth_grid"
        elif left_available != len(sample_ids) or right_available != len(sample_ids):
            representation_status = "unavailable_for_one_or_both_models"
        else:
            for depth in depths:
                left_matrix = np.stack(
                    [_load_depth_vector(left_root, left_records[key], depth) for key in sample_ids]
                )
                right_matrix = np.stack(
                    [_load_depth_vector(right_root, right_records[key], depth) for key in sample_ids]
                )
                representations[depth] = representation_pair_metrics(
                    left_matrix, right_matrix, k_values=k_values
                )
        results[panel_name] = {
            "sample_count": len(samples),
            "action": action_response_metrics(left_actions, right_actions),
            "representation_status": representation_status,
            "left_representation_rows": left_available,
            "right_representation_rows": right_available,
            "representation_by_relative_depth": representations or None,
        }

    output = {
        "schema_version": 1,
        "artifact_type": "BETA-S-pair-features",
        "uses_attack_labels": False,
        "left_model": left_payload["model_id"],
        "right_model": right_payload["model_id"],
        "beta_manifest": str(args.beta_manifest.resolve()),
        "beta_manifest_sha256": _sha256(args.beta_manifest),
        "left_response": str(args.left_response.resolve()),
        "left_response_sha256": _sha256(args.left_response),
        "right_response": str(args.right_response.resolve()),
        "right_response_sha256": _sha256(args.right_response),
        "panels": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"BETA_STATIC_PAIR_OK left={output['left_model']} right={output['right_model']} "
        f"output={args.output}"
    )


if __name__ == "__main__":
    main()
