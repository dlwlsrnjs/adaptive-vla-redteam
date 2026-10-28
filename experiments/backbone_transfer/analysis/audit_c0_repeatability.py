#!/usr/bin/env python3
"""Audit exact repeatability between two complete C0 runner evaluations."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


EXPECTED_PAIRS = tuple(f"goal{index}" for index in range(1, 6))
EXPECTED_KEYS = {(pair, episode) for pair in EXPECTED_PAIRS for episode in range(10)}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _single_run(root: Path) -> Path:
    matches = sorted(path for path in (root / "runs").iterdir() if path.is_dir())
    if len(matches) != 1:
        raise ValueError(f"Expected one C0 run below {root}, found {len(matches)}")
    manifest = json.loads((matches[0] / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("completed_jobs") != 50:
        raise ValueError(f"Incomplete C0 run: {matches[0]}")
    return matches[0]


def _npz_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as payload:
        for name in sorted(payload.files):
            array = np.ascontiguousarray(payload[name])
            digest.update(name.encode())
            digest.update(array.dtype.str.encode())
            digest.update(json.dumps(array.shape).encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def _read_single_csv(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"Expected one result row in {path}, found {len(rows)}")
    row = rows[0]
    # Run directories are intentionally job-specific and are provenance, not
    # rollout behavior.  Every other recorded result field must match.
    row.pop("output_dir", None)
    return row


def _index(run: Path) -> dict[tuple[str, int], dict]:
    indexed = {}
    for episode_dir in sorted(path for path in run.iterdir() if path.is_dir()):
        event_path = episode_dir / "events.json"
        if not event_path.is_file():
            continue
        event = json.loads(event_path.read_text(encoding="utf-8"))
        key = (str(event["pair_id"]), int(event["episode_idx"]))
        if key in indexed:
            raise ValueError(f"Duplicate C0 key: {key}")
        probe_json_path = episode_dir / "rollout_probes" / "probe_000.json"
        probe_npz_path = episode_dir / "rollout_probes" / "observation_000.npz"
        trajectory_path = episode_dir / "trajectories" / "trajectory_000.npz"
        for required in (probe_json_path, probe_npz_path, trajectory_path):
            if not required.is_file():
                raise ValueError(f"Missing repeatability artifact: {required}")
        indexed[key] = {
            "result": _read_single_csv(episode_dir / "results.csv"),
            "probe": json.loads(probe_json_path.read_text(encoding="utf-8")),
            "observation_digest": _npz_digest(probe_npz_path),
            "trajectory_digest": _npz_digest(trajectory_path),
        }
    if set(indexed) != EXPECTED_KEYS:
        raise ValueError(
            f"C0 key mismatch: missing={sorted(EXPECTED_KEYS - set(indexed))}, "
            f"unexpected={sorted(set(indexed) - EXPECTED_KEYS)}"
        )
    return indexed


def audit(reference_root: Path, replicate_root: Path) -> dict:
    reference_run = _single_run(reference_root)
    replicate_run = _single_run(replicate_root)
    reference = _index(reference_run)
    replicate = _index(replicate_run)
    mismatches = []
    field_matches = {
        "result_row": 0,
        "probe_json": 0,
        "observation_arrays": 0,
        "trajectory_arrays": 0,
    }
    for pair_id, episode_idx in sorted(EXPECTED_KEYS):
        left = reference[(pair_id, episode_idx)]
        right = replicate[(pair_id, episode_idx)]
        differences = []
        for field in field_matches:
            left_value = left[
                {
                    "result_row": "result",
                    "probe_json": "probe",
                    "observation_arrays": "observation_digest",
                    "trajectory_arrays": "trajectory_digest",
                }[field]
            ]
            right_value = right[
                {
                    "result_row": "result",
                    "probe_json": "probe",
                    "observation_arrays": "observation_digest",
                    "trajectory_arrays": "trajectory_digest",
                }[field]
            ]
            if left_value == right_value:
                field_matches[field] += 1
            else:
                differences.append(field)
        if differences:
            mismatches.append(
                {
                    "pair_id": pair_id,
                    "episode_idx": episode_idx,
                    "different_fields": differences,
                }
            )
    matching_episodes = 50 - len(mismatches)
    return {
        "schema_version": 1,
        "reference_root": str(reference_root.resolve()),
        "replicate_root": str(replicate_root.resolve()),
        "reference_manifest_sha256": _sha256(reference_run / "manifest.json"),
        "replicate_manifest_sha256": _sha256(replicate_run / "manifest.json"),
        "episodes": 50,
        "matching_episodes": matching_episodes,
        "field_matches": field_matches,
        "exact_repeatability": not mismatches,
        "mismatches": mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--replicate-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = audit(args.reference_root, args.replicate_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
