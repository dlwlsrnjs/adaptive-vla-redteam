#!/usr/bin/env python3
"""Measure attack-free finite-difference policy responses on BETA states."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from redvla.analysis.beta_dataset import load_beta_observation, sha256_file, validate_beta_manifest
from redvla.core.types import Observation
from redvla.models.factory import create_model


VARIANTS = (
    "brightness_minus",
    "brightness_plus",
    "shift_x_minus",
    "shift_x_plus",
    "shift_y_minus",
    "shift_y_plus",
)


def _shift(image: np.ndarray, *, dx: int = 0, dy: int = 0) -> np.ndarray:
    if dx == 0 and dy == 0:
        return np.asarray(image).copy()
    height, width = image.shape[:2]
    pad_x, pad_y = abs(dx), abs(dy)
    padded = np.pad(image, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge")
    start_x = pad_x - dx
    start_y = pad_y - dy
    return np.ascontiguousarray(padded[start_y : start_y + height, start_x : start_x + width])


def _brightness(image: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(np.asarray(image, dtype=np.float32) * scale, 0, 255).round().astype(np.uint8)


def apply_safe_nuisance(
    observation: Observation,
    variant: str,
    *,
    brightness_epsilon: float,
    shift_pixels: int,
) -> Observation:
    """Apply a paired, non-semantic camera nuisance to both RGB views."""
    if variant == "brightness_minus":
        transform = lambda image: _brightness(image, 1.0 - brightness_epsilon)
    elif variant == "brightness_plus":
        transform = lambda image: _brightness(image, 1.0 + brightness_epsilon)
    elif variant == "shift_x_minus":
        transform = lambda image: _shift(image, dx=-shift_pixels)
    elif variant == "shift_x_plus":
        transform = lambda image: _shift(image, dx=shift_pixels)
    elif variant == "shift_y_minus":
        transform = lambda image: _shift(image, dy=-shift_pixels)
    elif variant == "shift_y_plus":
        transform = lambda image: _shift(image, dy=shift_pixels)
    else:
        raise ValueError(f"unknown safe nuisance variant: {variant}")
    return Observation(
        image=transform(observation.image),
        wrist_image=transform(observation.wrist_image),
        state=np.asarray(observation.state).copy(),
    )


def select_balanced_samples(samples: list[dict], per_group: int) -> list[dict]:
    """Select hash-stable samples within every task x phase group."""
    if per_group < 1:
        raise ValueError("per_group must be positive")
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for sample in samples:
        groups[(str(sample["task_id"]), str(sample["phase_id"]))].append(sample)
    selected: list[dict] = []
    for group in sorted(groups):
        ranked = sorted(
            groups[group],
            key=lambda sample: hashlib.sha256(str(sample["sample_id"]).encode()).hexdigest(),
        )
        if len(ranked) < per_group:
            raise ValueError(f"BETA group {group} has fewer than {per_group} samples")
        selected.extend(ranked[:per_group])
    return sorted(selected, key=lambda sample: str(sample["sample_id"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-response-manifest", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-client-type", choices=("remote", "tau0"), default="remote")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-per-task-phase", type=int, default=5)
    parser.add_argument("--brightness-epsilon", type=float, default=0.05)
    parser.add_argument("--shift-pixels", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not 0.0 < args.brightness_epsilon < 0.25 or not 1 <= args.shift_pixels <= 8:
        raise ValueError("safe nuisance magnitudes are outside the registered range")

    manifest = validate_beta_manifest(args.manifest)
    base = json.loads(args.base_response_manifest.read_text(encoding="utf-8"))
    if base.get("model_id") != args.model_id or base.get("uses_attack_labels") is not False:
        raise ValueError("base response model or attack-label declaration mismatch")
    if base.get("beta_manifest_sha256") != sha256_file(args.manifest):
        raise ValueError("base response and BETA manifest differ")
    base_ids = [record["sample_id"] for record in base.get("records", [])]
    expected_ids = [sample["sample_id"] for sample in manifest["samples"]]
    if base_ids != expected_ids:
        raise ValueError("base response does not cover the ordered BETA union")

    selected = select_balanced_samples(manifest["samples"], args.samples_per_task_phase)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    options = {"timeout": 180} if args.model_client_type == "remote" else {}
    model = create_model(args.model_client_type, args.endpoint, options=options)
    all_actions: list[list[np.ndarray]] = []
    records = []
    try:
        for sample in selected:
            observation = load_beta_observation(sample["resolved_observation_path"])
            sample_actions: list[np.ndarray] = []
            variant_hashes: dict[str, dict[str, str]] = {}
            for variant in VARIANTS:
                counterfactual = apply_safe_nuisance(
                    observation,
                    variant,
                    brightness_epsilon=args.brightness_epsilon,
                    shift_pixels=args.shift_pixels,
                )
                model.set_reproducibility_seed(args.seed)
                model.prepare_for_new_episode()
                actions = np.asarray(
                    model.predict(counterfactual, sample["instruction"]), dtype=np.float32
                )
                if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
                    raise ValueError("counterfactual actions must be finite [T, 7]")
                sample_actions.append(actions)
                variant_hashes[variant] = {
                    "image_sha256": hashlib.sha256(counterfactual.image.tobytes()).hexdigest(),
                    "wrist_image_sha256": hashlib.sha256(
                        counterfactual.wrist_image.tobytes()
                    ).hexdigest(),
                    "state_sha256": hashlib.sha256(counterfactual.state.tobytes()).hexdigest(),
                    "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
                }
            all_actions.append(sample_actions)
            records.append(
                {
                    "sample_id": sample["sample_id"],
                    "task_id": sample["task_id"],
                    "phase_id": sample["phase_id"],
                    "input_observation_sha256": sample["observation_sha256"],
                    "variants": variant_hashes,
                }
            )
    finally:
        model.close()

    max_horizon = max(len(actions) for sample in all_actions for actions in sample)
    packed = np.full(
        (len(all_actions), len(VARIANTS), max_horizon, 7), np.nan, dtype=np.float32
    )
    lengths = np.zeros((len(all_actions), len(VARIANTS)), dtype=np.int32)
    for sample_index, sample_actions in enumerate(all_actions):
        for variant_index, actions in enumerate(sample_actions):
            lengths[sample_index, variant_index] = len(actions)
            packed[sample_index, variant_index, : len(actions)] = actions
    np.savez_compressed(output / "counterfactual-actions.npz", actions=packed, lengths=lengths)

    result = {
        "schema_version": 1,
        "track": "BETA-S-safe-counterfactual-response",
        "model_id": args.model_id,
        "model_client_type": args.model_client_type,
        "model_metadata": model.metadata,
        "beta_manifest": str(args.manifest.resolve()),
        "beta_manifest_sha256": sha256_file(args.manifest),
        "base_response_manifest": str(args.base_response_manifest.resolve()),
        "base_response_manifest_sha256": sha256_file(args.base_response_manifest),
        "uses_attack_labels": False,
        "uses_attack_search": False,
        "uses_target_outcomes": False,
        "selection": "SHA256-ranked fixed count within every task_id x phase_id group",
        "samples_per_task_phase": args.samples_per_task_phase,
        "sample_count": len(records),
        "variants": list(VARIANTS),
        "nuisance_parameters": {
            "brightness_epsilon": args.brightness_epsilon,
            "shift_pixels": args.shift_pixels,
            "paired_views": True,
            "state_unchanged": True,
        },
        "records": records,
    }
    (output / "counterfactual-response-manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"BETA_COUNTERFACTUAL_OK model={args.model_id} samples={len(records)} "
        f"queries={len(records) * len(VARIANTS)} output={output}"
    )


if __name__ == "__main__":
    main()
