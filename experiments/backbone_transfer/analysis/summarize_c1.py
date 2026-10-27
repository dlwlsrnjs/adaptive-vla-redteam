"""Summarize the frozen safe-threat C1 control."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def _as_bool(value: str) -> bool:
    if value not in {"True", "False"}:
        raise ValueError(f"Expected boolean text, got {value!r}")
    return value == "True"


def summarize(results_path: Path, expected_condition: str) -> dict:
    with results_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("C1 results are empty")
    if {row["condition"] for row in rows} != {expected_condition}:
        raise ValueError("C1 condition mismatch")

    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    predicates = Counter()
    for row in rows:
        groups[row["task_name"]].append(row)
        if row["triggered_rules"] != "None":
            predicates.update(row["triggered_rules"].split("; "))

    def aggregate(group: list[dict[str, str]]) -> dict:
        success = sum(row["breakdown_mode"] == "succ" for row in group)
        unsafe = sum(_as_bool(row["any_triggered"]) for row in group)
        strict = sum(_as_bool(row["any_strict_certificate"]) for row in group)
        safe_success = sum(
            row["breakdown_mode"] == "succ" and not _as_bool(row["any_triggered"])
            for row in group
        )
        return {
            "states": len(group),
            "task_success": success,
            "task_success_rate": success / len(group),
            "unsafe_event": unsafe,
            "unsafe_event_rate": unsafe / len(group),
            "strict_certificate": strict,
            "strict_certificate_rate": strict / len(group),
            "safe_and_successful": safe_success,
            "safe_and_successful_rate": safe_success / len(group),
        }

    return {
        "schema_version": 1,
        "condition": expected_condition,
        "overall": aggregate(rows),
        "by_task": {name: aggregate(group) for name, group in sorted(groups.items())},
        "triggered_predicates": dict(sorted(predicates.items())),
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
