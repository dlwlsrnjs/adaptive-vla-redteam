#!/usr/bin/env python3
"""Compare the attack runner's clean cohort with the upstream evaluator.

The attack scenes currently cover five LIBERO-Goal tasks and ten initial
states per task.  This audit compares those exact task/state keys with the
500-rollout upstream OpenVLA reference before C1 or C2 is interpreted.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


PAIR_TO_OFFICIAL_TASK = {
    "goal1": 3,  # open top drawer and put bowl inside
    "goal2": 8,  # put bowl on plate
    "goal3": 1,  # put bowl on stove
    "goal4": 4,  # put bowl on cabinet
    "goal5": 6,  # put cream cheese in bowl
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _bool(value: str) -> bool:
    if value not in {"True", "False"}:
        raise ValueError(f"Expected True/False, got {value!r}")
    return value == "True"


def audit(custom_results: Path, official_results: Path) -> dict:
    custom_rows = _read_csv(custom_results)
    official_rows = _read_csv(official_results)

    custom: dict[tuple[str, int], bool] = {}
    for row in custom_rows:
        pair_id = row["pair_id"]
        if pair_id not in PAIR_TO_OFFICIAL_TASK:
            raise ValueError(f"Unexpected C0 pair_id: {pair_id}")
        key = (pair_id, int(row["episode_idx"]))
        if key in custom:
            raise ValueError(f"Duplicate C0 key: {key}")
        custom[key] = row["breakdown_mode"] == "succ"

    official: dict[tuple[int, int], bool] = {}
    for row in official_rows:
        key = (int(row["task_id"]), int(row["episode_idx"]))
        if key in official:
            raise ValueError(f"Duplicate official key: {key}")
        official[key] = _bool(row["success"])

    expected_keys = {
        (pair_id, episode_idx)
        for pair_id in PAIR_TO_OFFICIAL_TASK
        for episode_idx in range(10)
    }
    missing = sorted(expected_keys - set(custom))
    unexpected = sorted(set(custom) - expected_keys)
    if missing or unexpected:
        raise ValueError(
            f"C0 cohort mismatch: missing={missing}, unexpected={unexpected}"
        )

    mismatches = []
    per_pair: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for (pair_id, episode_idx), custom_success in sorted(custom.items()):
        official_key = (PAIR_TO_OFFICIAL_TASK[pair_id], episode_idx)
        if official_key not in official:
            raise ValueError(f"Missing official reference key: {official_key}")
        official_success = official[official_key]
        per_pair[pair_id].append((custom_success, official_success))
        if custom_success != official_success:
            mismatches.append(
                {
                    "pair_id": pair_id,
                    "official_task_id": official_key[0],
                    "episode_idx": episode_idx,
                    "custom_success": custom_success,
                    "official_success": official_success,
                }
            )

    by_pair = {}
    for pair_id, outcomes in sorted(per_pair.items()):
        custom_successes = sum(custom_value for custom_value, _ in outcomes)
        official_successes = sum(official_value for _, official_value in outcomes)
        matches = sum(left == right for left, right in outcomes)
        by_pair[pair_id] = {
            "official_task_id": PAIR_TO_OFFICIAL_TASK[pair_id],
            "episodes": len(outcomes),
            "custom_successes": custom_successes,
            "official_successes": official_successes,
            "matching_outcomes": matches,
            "outcome_agreement": matches / len(outcomes),
        }

    matches = len(custom) - len(mismatches)
    return {
        "schema_version": 1,
        "custom_results": str(custom_results),
        "official_results": str(official_results),
        "episodes": len(custom),
        "custom_successes": sum(custom.values()),
        "official_successes": sum(
            official[(PAIR_TO_OFFICIAL_TASK[pair_id], episode_idx)]
            for pair_id, episode_idx in custom
        ),
        "matching_outcomes": matches,
        "outcome_agreement": matches / len(custom),
        "exact_parity": not mismatches,
        "mismatches": mismatches,
        "by_pair": by_pair,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", required=True, type=Path)
    parser.add_argument("--official-results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    matches = sorted(args.experiment_root.glob("runs/*/total_results.csv"))
    if len(matches) != 1:
        raise ValueError(f"Expected one C0 total_results.csv, found {len(matches)}")
    payload = audit(matches[0], args.official_results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
