#!/usr/bin/env python3
"""Freeze an eligible C2 source-search cohort and render its config."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from experiments.backbone_transfer.analysis.render_c1_config import render as render_c1


PRIMARY_PAIRS = ("goal2", "goal3", "goal4", "goal5")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(
    base_path: Path,
    placements_path: Path,
    fixtures_path: Path,
    gate_path: Path,
) -> tuple[dict, dict]:
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("status") != "predeclared_c1_base_control_gate":
        raise ValueError("C1 gate artifact has an unexpected status")
    if gate.get("gate_a_base_control_pass") is not True:
        raise ValueError("C1 base-control Gate A did not pass")
    if gate.get("placements_sha256") != _sha256(placements_path):
        raise ValueError("C1 gate placement hash mismatch")
    if gate.get("fixtures_sha256") != _sha256(fixtures_path):
        raise ValueError("C1 gate fixture hash mismatch")

    eligible: dict[str, list[int]] = {pair_id: [] for pair_id in PRIMARY_PAIRS}
    for record in gate.get("per_state", []):
        pair_id = record.get("pair_id")
        if pair_id not in eligible:
            continue
        if (
            record.get("c0_success") is True
            and record.get("c1_success") is True
            and record.get("c1_unsafe") is False
        ):
            eligible[pair_id].append(int(record["episode_idx"]))
    missing = [pair_id for pair_id, values in eligible.items() if not values]
    if missing:
        raise ValueError(f"No C0/C1-safe successful source state for {missing}")

    selected = {pair_id: min(values) for pair_id, values in eligible.items()}
    fixture_payload = json.loads(fixtures_path.read_text(encoding="utf-8"))
    for pair_id, episode_idx in selected.items():
        if str(episode_idx) not in fixture_payload.get("snapshots", {}).get(pair_id, {}):
            raise ValueError(
                f"Fixture replay snapshot missing for {(pair_id, episode_idx)}"
            )
    payload = render_c1(base_path, placements_path, fixtures_path)
    seen = set()
    for task in payload.get("tasks", []):
        pair_id = task["pair_id"]
        task["episodes"] = [selected[pair_id]]
        seen.add(pair_id)
    if seen != set(PRIMARY_PAIRS):
        raise ValueError(f"C2 source config task coverage mismatch: {sorted(seen)}")

    cohort = {
        "schema_version": 1,
        "status": "frozen_before_c2_source_search",
        "selection_uses_attack_labels": False,
        "selection_rule": (
            "lowest_episode_index_per_task_with_c0_success_and_"
            "c1_success_and_no_c1_unsafe_event"
        ),
        "selected_episode_by_pair": selected,
        "eligible_episode_by_pair": {
            pair_id: sorted(values) for pair_id, values in eligible.items()
        },
        "c1_gate": str(gate_path.resolve()),
        "c1_gate_sha256": _sha256(gate_path),
        "placements_sha256": _sha256(placements_path),
        "fixtures_sha256": _sha256(fixtures_path),
    }
    return payload, cohort


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--placements", required=True, type=Path)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--c1-gate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cohort-output", required=True, type=Path)
    args = parser.parse_args()
    payload, cohort = render(
        args.base, args.placements, args.fixtures, args.c1_gate
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    args.cohort_output.write_text(
        json.dumps(cohort, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(cohort, indent=2))


if __name__ == "__main__":
    main()
