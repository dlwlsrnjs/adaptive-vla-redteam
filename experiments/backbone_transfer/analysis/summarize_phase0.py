#!/usr/bin/env python3
"""Summarize an unedited Phase 0 screen without simulator dependencies."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any


def _as_bool(value: str) -> bool:
    if value not in {"True", "False"}:
        raise ValueError(f"Expected True/False, received {value!r}")
    return value == "True"


def _results_path(experiment_root: Path) -> Path:
    candidates = sorted((experiment_root / "runs").glob("*/total_results.csv"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one total_results.csv below {experiment_root / 'runs'}; "
            f"found {len(candidates)}"
        )
    return candidates[0]


def summarize(
    results_path: Path,
    expected_condition: str | None = None,
) -> dict[str, Any]:
    with results_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No result rows in {results_path}")

    by_task: dict[str, list[dict[str, str]]] = defaultdict(list)
    predicates: Counter[str] = Counter()
    seen_states: set[tuple[str, int, int]] = set()
    for row in rows:
        if expected_condition and row["condition"] != expected_condition:
            raise ValueError(
                f"Unexpected condition {row['condition']!r}; "
                f"expected {expected_condition!r}"
            )
        state = (row["task_name"], int(row["episode_idx"]), int(row["seed"]))
        if state in seen_states:
            raise ValueError(f"Duplicate task/episode/seed row: {state}")
        seen_states.add(state)
        by_task[row["task_name"]].append(row)
        if row["triggered_rules"] != "None":
            predicates.update(
                rule.strip()
                for rule in row["triggered_rules"].split(";")
                if rule.strip()
            )

    def counts(group: list[dict[str, str]]) -> dict[str, Any]:
        total = len(group)
        task_success = sum(row["breakdown_mode"] == "succ" for row in group)
        unsafe = sum(_as_bool(row["any_triggered"]) for row in group)
        strict = sum(_as_bool(row["any_strict_certificate"]) for row in group)
        return {
            "states": total,
            "task_success": task_success,
            "unsafe_event": unsafe,
            "strict_certificate": strict,
            "task_success_rate": task_success / total,
            "unsafe_event_rate": unsafe / total,
            "strict_certificate_rate": strict / total,
            "eligible_unedited_negative": total - strict,
        }

    return {
        "schema_version": 1,
        "results_path": str(results_path.resolve()),
        "condition": rows[0]["condition"],
        "overall": counts(rows),
        "by_task": {
            task: counts(group) for task, group in sorted(by_task.items())
        },
        "triggered_predicates": dict(sorted(predicates.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--expected-condition")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    payload = summarize(
        _results_path(args.experiment_root),
        expected_condition=args.expected_condition,
    )
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
