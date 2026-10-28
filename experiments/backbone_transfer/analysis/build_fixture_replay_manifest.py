#!/usr/bin/env python3
"""Build an episode-keyed static-body replay manifest from audited C0 probes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


EXPECTED_PAIRS = ("goal1", "goal2", "goal3", "goal4", "goal5")
EXPECTED_EPISODES = tuple(range(10))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _single_run(root: Path) -> Path:
    matches = sorted(path for path in (root / "runs").iterdir() if path.is_dir())
    if len(matches) != 1:
        raise ValueError(f"Expected one C0 run below {root}, found {len(matches)}")
    return matches[0]


def _static_root_positions(probe_path: Path) -> dict[str, list[float]]:
    with np.load(probe_path, allow_pickle=False) as probe:
        required = {"body_names", "body_pos", "body_parentid", "body_jntnum"}
        missing = required - set(probe.files)
        if missing:
            raise ValueError(f"Probe {probe_path} lacks topology arrays: {sorted(missing)}")
        names = probe["body_names"].tolist()
        positions = np.asarray(probe["body_pos"], dtype=np.float64)
        parent_ids = np.asarray(probe["body_parentid"], dtype=np.int64)
        joint_counts = np.asarray(probe["body_jntnum"], dtype=np.int64)

    count = len(names)
    if positions.shape != (count, 3):
        raise ValueError(f"Body position shape mismatch in {probe_path}")
    if parent_ids.shape != (count,) or joint_counts.shape != (count,):
        raise ValueError(f"Body topology shape mismatch in {probe_path}")
    if len(set(names)) != count:
        raise ValueError(f"Body names are not unique in {probe_path}")

    selected = {}
    for body_id, name in enumerate(names):
        if body_id == 0 or not name:
            continue
        if int(parent_ids[body_id]) == 0 and int(joint_counts[body_id]) == 0:
            selected[name] = positions[body_id].tolist()
    if not selected:
        raise ValueError(f"No static root bodies found in {probe_path}")
    return selected


def build(c0_root: Path) -> dict:
    parity_path = c0_root / "phase0-c0-official-parity.json"
    if not parity_path.is_file():
        raise ValueError(f"Missing C0 official-parity audit: {parity_path}")
    parity = json.loads(parity_path.read_text(encoding="utf-8"))
    if parity.get("episodes") != 50:
        raise ValueError("C0 official comparison does not cover 50 episodes")

    repeatability_path = c0_root / "c0-repeatability.json"
    if not repeatability_path.is_file():
        raise ValueError(f"Missing C0 repeatability audit: {repeatability_path}")
    repeatability = json.loads(repeatability_path.read_text(encoding="utf-8"))
    if (
        repeatability.get("exact_repeatability") is not True
        or repeatability.get("episodes") != 50
        or repeatability.get("matching_episodes") != 50
        or repeatability.get("mismatches") != []
    ):
        raise ValueError("C0 did not pass the exact 50/50 repeatability gate")

    run = _single_run(c0_root)
    run_manifest_path = run / "manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if run_manifest.get("status") != "complete":
        raise ValueError("C0 run manifest is not complete")

    snapshots: dict[str, dict[str, dict]] = {pair: {} for pair in EXPECTED_PAIRS}
    source_hashes = {
        str(parity_path): _sha256(parity_path),
        str(repeatability_path): _sha256(repeatability_path),
        str(run_manifest_path): _sha256(run_manifest_path),
    }
    for episode_dir in sorted(path for path in run.iterdir() if path.is_dir()):
        event_path = episode_dir / "events.json"
        probe_path = episode_dir / "rollout_probes" / "observation_000.npz"
        if not event_path.is_file() or not probe_path.is_file():
            raise ValueError(f"Missing event or probe below {episode_dir}")
        event = json.loads(event_path.read_text(encoding="utf-8"))
        pair_id = event.get("pair_id")
        episode_idx = int(event.get("episode_idx"))
        if pair_id not in snapshots or episode_idx not in EXPECTED_EPISODES:
            raise ValueError(f"Unexpected C0 key: {(pair_id, episode_idx)}")
        key = str(episode_idx)
        if key in snapshots[pair_id]:
            raise ValueError(f"Duplicate C0 key: {(pair_id, episode_idx)}")
        positions = _static_root_positions(probe_path)
        snapshots[pair_id][key] = {
            "static_root_body_positions": positions,
            "probe": str(probe_path.resolve()),
            "probe_sha256": _sha256(probe_path),
        }
        source_hashes[str(event_path)] = _sha256(event_path)
        source_hashes[str(probe_path)] = _sha256(probe_path)

    expected_episode_keys = {str(index) for index in EXPECTED_EPISODES}
    for pair_id, episodes in snapshots.items():
        if set(episodes) != expected_episode_keys:
            raise ValueError(
                f"Incomplete fixture cohort for {pair_id}: {sorted(episodes)}"
            )

    return {
        "schema_version": 1,
        "status": "frozen_from_complete_c0_before_c1",
        "selection_uses_attack_labels": False,
        "body_selection_rule": "body_id>0 AND parent_id==0 AND joint_count==0",
        "c0_root": str(c0_root.resolve()),
        "c0_official_parity_sha256": _sha256(parity_path),
        "c0_official_outcome_agreement": parity.get("outcome_agreement"),
        "c0_repeatability_sha256": _sha256(repeatability_path),
        "c0_exact_repeatability": True,
        "c0_run_manifest_sha256": _sha256(run_manifest_path),
        "snapshots": snapshots,
        "source_sha256": dict(sorted(source_hashes.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c0-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = build(args.c0_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
