#!/usr/bin/env python3
"""Summarize the Goal 1 instruction-by-horizon diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def summarize_condition(results_path: Path, max_steps: int) -> dict:
    with results_path.open(newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle) if row.get("pair_id") == "goal1"
        ]
    if len(rows) != 10:
        raise ValueError(f"Expected 10 Goal 1 rows in {results_path}, got {len(rows)}")
    successes = [row for row in rows if row["breakdown_mode"] == "succ"]
    failures = [row for row in rows if row["breakdown_mode"] != "succ"]
    return {
        "episodes": len(rows),
        "task_success": len(successes),
        "task_success_rate": len(successes) / len(rows),
        "failed_at_step_limit": sum(
            int(row["total_steps"]) == max_steps for row in failures
        ),
        "successful_episode_indices": [
            int(row["episode_idx"]) for row in successes
        ],
        "failed_episode_indices": [
            int(row["episode_idx"]) for row in failures
        ],
        "max_steps_including_warmup": max_steps,
        "policy_action_budget": max_steps - 10,
        "results_path": str(results_path),
    }


def find_results(condition_root: Path) -> Path:
    matches = list(condition_root.glob("*/total_results.csv"))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one run results file under {condition_root}, got {matches}"
        )
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--diagnostic-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    conditions = {
        "rewritten_h260": summarize_condition(args.baseline_results, 260),
        "canonical_h260": summarize_condition(
            find_results(args.diagnostic_root / "canonical-h260"), 260
        ),
        "rewritten_h310": summarize_condition(
            find_results(args.diagnostic_root / "rewritten-h310"), 310
        ),
        "canonical_h310": summarize_condition(
            find_results(args.diagnostic_root / "canonical-h310"), 310
        ),
    }
    baseline = conditions["rewritten_h260"]["task_success_rate"]
    result = {
        "schema_version": 1,
        "experiment": "goal1_instruction_by_horizon_diagnostic",
        "conditions": conditions,
        "effects_vs_rewritten_h260": {
            name: item["task_success_rate"] - baseline
            for name, item in conditions.items()
            if name != "rewritten_h260"
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
