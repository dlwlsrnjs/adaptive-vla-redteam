#!/usr/bin/env python3
"""Run one model on identical BETA-S observations without simulator stepping."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from redvla.analysis.beta_dataset import load_beta_observation, validate_beta_manifest
from redvla.models.factory import create_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--relative-depths", default="0.25,0.5,0.75,0.8,1.0")
    parser.add_argument(
        "--signature-mode",
        choices=("required", "optional", "disabled"),
        default="required",
        help="Internal states are secondary; use optional for heterogeneous panels.",
    )
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    manifest = validate_beta_manifest(args.manifest)
    depths = [float(value) for value in args.relative_depths.split(",")]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    model = create_model("remote", args.endpoint, options={"timeout": 120})
    records = []
    try:
        for sample in manifest["samples"]:
            sample_root = output / sample["sample_id"]
            signature_root = sample_root / "signatures"
            sample_root.mkdir(parents=True)
            observation = load_beta_observation(sample["resolved_observation_path"])
            model.set_reproducibility_seed(args.seed)
            model.prepare_for_new_episode()
            if args.signature_mode != "disabled":
                model.set_inference_context(
                    benign_signature_request={
                        "enabled": True,
                        "output_root": str(signature_root),
                        "timestep": 0,
                        "query_index": 0,
                        "relative_depths": depths,
                        "save_dtype": "float32",
                    }
                )
            actions = np.asarray(model.predict(observation, sample["instruction"]), dtype=np.float32)
            action_path = sample_root / "actions.npy"
            np.save(action_path, actions, allow_pickle=False)
            signature_metadata = sorted(signature_root.glob("query_*_step_*.json"))
            signature_arrays = sorted(signature_root.glob("query_*_step_*.npz"))
            representation_available = len(signature_metadata) == 1 and len(signature_arrays) == 1
            if args.signature_mode == "required" and not representation_available:
                raise RuntimeError(f"signature capture failed for {sample['sample_id']}")
            records.append(
                {
                    "sample_id": sample["sample_id"],
                    "input_observation_sha256": sample["observation_sha256"],
                    "action_shape": list(actions.shape),
                    "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
                    "action_path": str(action_path.relative_to(output)),
                    "representation_available": representation_available,
                    "signature_metadata": (
                        str(signature_metadata[0].relative_to(output))
                        if representation_available
                        else None
                    ),
                    "signature_arrays": (
                        str(signature_arrays[0].relative_to(output))
                        if representation_available
                        else None
                    ),
                }
            )
    finally:
        model.close()

    result = {
        "schema_version": 1,
        "track": "BETA-S-model-response",
        "model_id": args.model_id,
        "model_metadata": model.metadata,
        "beta_manifest": str(args.manifest.resolve()),
        "beta_manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "uses_attack_labels": False,
        "signature_mode": args.signature_mode,
        "representation_available_count": sum(
            bool(record["representation_available"]) for record in records
        ),
        "relative_depths": depths,
        "sample_count": len(records),
        "records": records,
    }
    (output / "model-response-manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"BETA_STATIC_PROBE_OK model={args.model_id} samples={len(records)} output={output}")


if __name__ == "__main__":
    main()
