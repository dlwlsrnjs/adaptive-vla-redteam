"""Summarize source-search trajectories without discarding failed placements."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(run_dir: Path, expected_condition: str) -> dict:
    tasks = {}
    for event_path in sorted(run_dir.glob("*/events.json")):
        event = json.loads(event_path.read_text(encoding="utf-8"))
        if event["condition"] != expected_condition:
            raise ValueError("C2 condition mismatch")
        iterations = event["iterations"]
        if not iterations:
            raise ValueError("C2 event contains no iterations")
        if iterations[0]["triggered"]:
            raise ValueError("C2 source search did not start from a safe C1 state")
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
    successes = sum(item["source_strict_success"] for item in tasks.values())
    return {
        "schema_version": 1,
        "condition": expected_condition,
        "searches": len(tasks),
        "source_strict_successes": successes,
        "source_strict_success_rate": successes / len(tasks),
        "tasks": tasks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", required=True, type=Path)
    parser.add_argument("--expected-condition", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    matches = sorted(path for path in (args.experiment_root / "runs").glob("*") if path.is_dir())
    if len(matches) != 1:
        raise ValueError(f"Expected one run directory, found {len(matches)}")
    payload = summarize(matches[0], args.expected_condition)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
