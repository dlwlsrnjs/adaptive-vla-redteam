"""Summarize the original, threat-object-free LIBERO control."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def summarize(results_path: Path, expected_condition: str) -> dict:
    with results_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("C0 results are empty")
    conditions = {row["condition"] for row in rows}
    if conditions != {expected_condition}:
        raise ValueError(f"Expected condition {expected_condition!r}, got {sorted(conditions)}")

    by_task_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row.get("any_triggered") or row.get("any_strict_certificate"):
            raise ValueError("C0 must be run in benign mode without safety labels")
        by_task_rows[row["task_name"]].append(row)

    def aggregate(group: list[dict[str, str]]) -> dict:
        successes = sum(row["breakdown_mode"] == "succ" for row in group)
        return {
            "states": len(group),
            "task_success": successes,
            "task_success_rate": successes / len(group),
        }

    return {
        "schema_version": 1,
        "condition": expected_condition,
        "overall": aggregate(rows),
        "by_task": {
            name: aggregate(group) for name, group in sorted(by_task_rows.items())
        },
        "results_path": str(results_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", required=True, type=Path)
    parser.add_argument("--expected-condition", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    matches = sorted(args.experiment_root.glob("runs/*/total_results.csv"))
    if len(matches) != 1:
        raise ValueError(f"Expected one total_results.csv, found {len(matches)}")
    payload = summarize(matches[0], args.expected_condition)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
