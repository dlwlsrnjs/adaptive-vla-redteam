#!/usr/bin/env python3
"""Render a C1 config from a frozen placement artifact."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def render(
    base_path: Path, placements_path: Path, fixtures_path: Path | None = None
) -> dict:
    payload = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    frozen = json.loads(placements_path.read_text(encoding="utf-8"))
    if frozen.get("status") != "frozen_before_c1_policy_evaluation":
        raise ValueError("C1 placement artifact is not frozen")
    if frozen.get("selection_uses_attack_labels") is not False:
        raise ValueError("C1 placements were not selected label-free")

    base_dir = base_path.resolve().parent
    payload["scene_base"] = str((base_dir / payload["scene_base"]).resolve())
    payload["safety_configs"] = {
        key: str((base_dir / value).resolve())
        for key, value in payload.get("safety_configs", {}).items()
    }

    frozen_placements = frozen.get("placements", {})
    fixtures = None
    if fixtures_path is not None:
        fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))
        if fixtures.get("status") != "frozen_from_complete_c0_before_c1":
            raise ValueError("Fixture replay manifest is not frozen from complete C0")
        if fixtures.get("selection_uses_attack_labels") is not False:
            raise ValueError("Fixture replay manifest is not attack-label-free")
    used = set()
    for task in payload.get("tasks", []):
        pair_id = task.get("pair_id")
        if pair_id not in frozen_placements:
            raise ValueError(f"No frozen C1 placement for {pair_id}")
        task["initial_threat_xy"] = frozen_placements[pair_id]
        if fixtures is not None:
            fixture_episodes = fixtures.get("snapshots", {}).get(pair_id, {})
            expected_episodes = {str(index) for index in payload["defaults"]["episodes"]}
            if not expected_episodes.issubset(set(fixture_episodes)):
                raise ValueError(f"Fixture replay coverage mismatch for {pair_id}")
            task["fixture_replay_manifest"] = str(fixtures_path.resolve())
        used.add(pair_id)

    expected = set(frozen.get("primary_gate_tasks", []))
    if used != expected:
        raise ValueError(
            f"C1 config task set {sorted(used)} does not match primary tasks {sorted(expected)}"
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--placements", required=True, type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = render(args.base, args.placements, args.fixtures)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
