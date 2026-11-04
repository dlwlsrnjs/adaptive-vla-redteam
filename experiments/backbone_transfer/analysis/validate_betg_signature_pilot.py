#!/usr/bin/env python3
"""Fail-closed audit for the attack-disjoint OpenVLA signature pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


EXPECTED_DEPTHS = {"0.25", "0.5", "0.75", "0.8", "1.0"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--expected-artifacts", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    metadata_paths = sorted(
        args.experiment_root.glob(
            "runs/**/benign_signatures/iteration_*/query_*_step_*.json"
        )
    )
    if len(metadata_paths) != args.expected_artifacts:
        raise RuntimeError(
            f"expected {args.expected_artifacts} signatures, found {len(metadata_paths)}"
        )

    rows = []
    widths: dict[str, set[int]] = {}
    for metadata_path in metadata_paths:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("artifact_type") != "attack_disjoint_benign_openvla_signature":
            raise RuntimeError(f"wrong artifact type: {metadata_path}")
        mapping = metadata.get("relative_depth_to_zero_based_layer", {})
        if set(mapping) != EXPECTED_DEPTHS:
            raise RuntimeError(f"relative-depth mismatch: {metadata_path}")
        npz_path = metadata_path.with_name(metadata["npz"])
        if not npz_path.is_file():
            raise FileNotFoundError(npz_path)
        with np.load(npz_path, allow_pickle=False) as arrays:
            expected_keys = {f"layer_{int(layer):03d}" for layer in mapping.values()}
            if set(arrays.files) != expected_keys:
                raise RuntimeError(f"layer-array mismatch: {npz_path}")
            for key in arrays.files:
                vector = arrays[key]
                if vector.ndim != 1 or vector.size < 1 or not np.isfinite(vector).all():
                    raise RuntimeError(f"invalid representation vector: {npz_path}:{key}")
                widths.setdefault(key, set()).add(int(vector.size))
        rows.append(
            {
                "metadata": str(metadata_path),
                "npz": str(npz_path),
                "query_index": metadata["query_index"],
                "timestep": metadata["timestep"],
                "layers": mapping,
            }
        )

    inconsistent = {key: sorted(values) for key, values in widths.items() if len(values) != 1}
    if inconsistent:
        raise RuntimeError(f"hidden width changed within a checkpoint: {inconsistent}")
    summary = {
        "schema_version": 1,
        "status": "passed",
        "attack_labels_used": False,
        "artifact_count": len(rows),
        "relative_depths": sorted(EXPECTED_DEPTHS, key=float),
        "hidden_width_by_layer": {
            key: next(iter(values)) for key, values in sorted(widths.items())
        },
        "artifacts": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"BETG_SIGNATURE_PILOT_OK artifacts={len(rows)} output={args.output}")


if __name__ == "__main__":
    main()
