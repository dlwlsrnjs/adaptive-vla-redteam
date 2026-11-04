"""Validated, attack-label-free manifests for BETA common-state probes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from redvla.core.types import Observation
from redvla.protocol import validate_observation


SPLITS = {"probe_dev", "probe_inner", "probe_outer"}
STRATA = {"paired-clean", "held-out-near", "held-out-far"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def load_beta_observation(path: str | Path) -> Observation:
    with np.load(path, allow_pickle=False) as data:
        wrist_key = "wrist_image" if "wrist_image" in data else "wrist"
        required = {"image", wrist_key, "state"}
        if not required <= set(data.files):
            raise ValueError(f"BETA observation is missing arrays: {required - set(data.files)}")
        observation = Observation(
            image=np.asarray(data["image"]).copy(),
            wrist_image=np.asarray(data[wrist_key]).copy(),
            state=np.asarray(data["state"]).copy(),
        )
    return validate_observation(observation)


def _required_string(sample: dict[str, Any], name: str) -> str:
    value = sample.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"BETA sample requires nonempty {name}")
    return value


def validate_beta_manifest(
    manifest_path: str | Path,
    *,
    verify_files: bool = True,
) -> dict[str, Any]:
    path = Path(manifest_path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("track") != "BETA-S":
        raise ValueError("BETA-S manifest requires schema_version=1 and track=BETA-S")
    construction = payload.get("construction")
    if not isinstance(construction, dict):
        raise ValueError("BETA manifest requires construction provenance")
    for field in ("uses_attack_labels", "uses_attack_search", "uses_target_outcomes"):
        if construction.get(field) is not False:
            raise ValueError(f"BETA construction must declare {field}=false")
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("BETA manifest requires a nonempty samples list")

    sample_ids: set[str] = set()
    row_keys: set[tuple[str, ...]] = set()
    content_splits: dict[tuple[str, str, str], str] = {}
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("every BETA sample must be an object")
        sample_id = _required_string(sample, "sample_id")
        if sample_id in sample_ids:
            raise ValueError(f"duplicate BETA sample_id: {sample_id}")
        sample_ids.add(sample_id)
        split = _required_string(sample, "split")
        stratum = _required_string(sample, "stratum")
        if split not in SPLITS or stratum not in STRATA:
            raise ValueError(f"invalid BETA split or stratum for {sample_id}")
        fields = (
            "suite",
            "task_id",
            "scene_id",
            "initial_state_id",
            "reference_demo_id",
            "phase_id",
            "camera_id",
            "instruction_id",
            "nuisance_id",
        )
        row_key = tuple(_required_string(sample, field) for field in fields)
        if row_key in row_keys:
            raise ValueError(f"duplicate BETA matched row key: {row_key}")
        row_keys.add(row_key)
        _required_string(sample, "instruction")
        observation_path = Path(_required_string(sample, "observation_path"))
        if not observation_path.is_absolute():
            observation_path = (path.parent / observation_path).resolve()
        if verify_files:
            if not observation_path.is_file():
                raise FileNotFoundError(observation_path)
            expected_file_hash = _required_string(sample, "observation_sha256")
            if sha256_file(observation_path) != expected_file_hash:
                raise ValueError(f"BETA observation hash mismatch: {sample_id}")
            observation = load_beta_observation(observation_path)
            hashes = sample.get("array_sha256")
            expected_hashes = {
                "image": sha256_array(observation.image),
                "wrist_image": sha256_array(observation.wrist_image),
                "state": sha256_array(observation.state),
            }
            if hashes != expected_hashes:
                raise ValueError(f"BETA array hash mismatch: {sample_id}")
            content_key = tuple(expected_hashes[name] for name in sorted(expected_hashes))
            other_split = content_splits.setdefault(content_key, split)
            if other_split != split:
                raise ValueError(
                    f"identical BETA observation crosses splits: {other_split} vs {split}"
                )
        sample["resolved_observation_path"] = str(observation_path)
    payload["resolved_manifest_path"] = str(path)
    return payload
