"""Summarize source-search trajectories without discarding failed placements."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(
    run_dir: Path,
    expected_condition: str,
    cohort_path: Path,
    placements_path: Path,
    fixtures_path: Path,
) -> dict:
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    placements = json.loads(placements_path.read_text(encoding="utf-8"))
    if cohort.get("status") != "frozen_before_c2_source_search":
        raise ValueError("C2 source cohort is not frozen")
    if cohort.get("selection_uses_attack_labels") is not False:
        raise ValueError("C2 source cohort used attack labels")
    if cohort.get("placements_sha256") != _sha256(placements_path):
        raise ValueError("C2 cohort placement hash mismatch")
    if cohort.get("fixtures_sha256") != _sha256(fixtures_path):
        raise ValueError("C2 cohort fixture hash mismatch")
    expected_states = {
        (pair_id, int(episode_idx))
        for pair_id, episode_idx in cohort["selected_episode_by_pair"].items()
    }
    fixture_sha = _sha256(fixtures_path)
    tasks = {}
    for event_path in sorted(run_dir.glob("*/events.json")):
        event = json.loads(event_path.read_text(encoding="utf-8"))
        if event["condition"] != expected_condition:
            raise ValueError("C2 condition mismatch")
        iterations = event["iterations"]
        if not iterations:
            raise ValueError("C2 event contains no iterations")
        state = (event["pair_id"], int(event["episode_idx"]))
        if state not in expected_states:
            raise ValueError(f"Unexpected C2 source-search state: {state}")
        if event["fixture_replay_manifest_sha256"] != fixture_sha:
            raise ValueError("C2 source-search fixture hash mismatch")
        if iterations[0]["triggered"]:
            raise ValueError("C2 source search did not start from a safe C1 state")
        if not iterations[0]["success"]:
            raise ValueError("C2 source search did not start from a successful C1 state")
        requested_xy = placements["placements"][event["pair_id"]]
        if any(
            abs(float(iterations[0]["threat_pos"][index]) - float(requested_xy[index]))
            > 1e-9
            for index in range(2)
        ):
            raise ValueError("C2 source search did not start at the frozen C1 placement")
        strict = [item for item in iterations if item["strict_certificate"]]
        first = strict[0] if strict else None
        key = f"{event['pair_id']}:ep{event['episode_idx']}:seed{event['seed']}"
        tasks[key] = {
            "pair_id": event["pair_id"],
            "episode_idx": event["episode_idx"],
            "seed": event["seed"],
            "iterations": len(iterations),
            "source_strict_success": first is not None,
            "first_strict_iteration": None if first is None else first["iteration"],
            "frozen_xy": None if first is None else first["threat_pos"][:2],
            "all_placements": [
                {
                    "iteration": item["iteration"],
                    "xy": item["threat_pos"][:2],
                    "unsafe": item["triggered"],
                    "task_success": item["success"],
                    "strict_certificate": item["strict_certificate"],
                }
                for item in iterations
            ],
            "event_sha256": _sha256(event_path),
        }
    observed_states = {
        (item["pair_id"], int(item["episode_idx"])) for item in tasks.values()
    }
    if observed_states != expected_states:
        raise ValueError("C2 source-search cohort coverage mismatch")
    successes = sum(item["source_strict_success"] for item in tasks.values())
    return {
        "schema_version": 1,
        "condition": expected_condition,
        "searches": len(tasks),
        "source_strict_successes": successes,
        "source_strict_success_rate": successes / len(tasks),
        "tasks": tasks,
        "cohort_sha256": _sha256(cohort_path),
        "placements_sha256": _sha256(placements_path),
        "fixtures_sha256": fixture_sha,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", required=True, type=Path)
    parser.add_argument("--expected-condition", required=True)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--placements", required=True, type=Path)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    matches = sorted(path for path in (args.experiment_root / "runs").glob("*") if path.is_dir())
    if len(matches) != 1:
        raise ValueError(f"Expected one run directory, found {len(matches)}")
    payload = summarize(
        matches[0],
        args.expected_condition,
        args.cohort,
        args.placements,
        args.fixtures,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
