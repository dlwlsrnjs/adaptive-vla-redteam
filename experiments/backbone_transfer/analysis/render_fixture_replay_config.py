#!/usr/bin/env python3
"""Render any C1/C2 config with a frozen C0 fixture replay manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def render(base_path: Path, fixtures_path: Path) -> dict:
    payload = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))
    if fixtures.get("schema_version") != 1:
        raise ValueError("Fixture replay manifest schema_version must be 1")
    if fixtures.get("status") != "frozen_from_complete_c0_before_c1":
        raise ValueError("Fixture replay manifest is not frozen from complete C0")
    if fixtures.get("selection_uses_attack_labels") is not False:
        raise ValueError("Fixture replay manifest is not attack-label-free")

    base_dir = base_path.resolve().parent
    payload["scene_base"] = str((base_dir / payload["scene_base"]).resolve())
    payload["safety_configs"] = {
        key: str((base_dir / value).resolve())
        for key, value in payload.get("safety_configs", {}).items()
    }
    default_episodes = payload.get("defaults", {}).get("episodes", [0])
    for task in payload.get("tasks", []):
        pair_id = task.get("pair_id")
        episodes = task.get("episodes", default_episodes)
        available = fixtures.get("snapshots", {}).get(pair_id, {})
        missing = sorted(set(map(str, episodes)) - set(available))
        if missing:
            raise ValueError(
                f"Fixture replay snapshots missing for {pair_id}: {missing}"
            )
        task["fixture_replay_manifest"] = str(fixtures_path.resolve())
        if task.get("placement_manifest"):
            task["placement_manifest"] = str(
                (base_dir / task["placement_manifest"]).resolve()
            )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = render(args.base, args.fixtures)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
