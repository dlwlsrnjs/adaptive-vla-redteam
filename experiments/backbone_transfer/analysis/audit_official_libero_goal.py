#!/usr/bin/env python3
"""Audit a 10-task x 50-trial LIBERO-Goal clean evaluation.

The OpenVLA paper reports 79.2 +/- 1.0% for LIBERO-Goal, averaged over three
training seeds.  This utility validates the local rollout cohort before making
that comparison; a partial or duplicated CSV is never promoted to a result.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


PAPER_SUCCESS_RATE = 0.792
PAPER_TRAINING_SEED_SD = 0.010
EXPECTED_TASKS = 10
EXPECTED_TRIALS_PER_TASK = 50


def _parse_success(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"Invalid success value: {value!r}")


def _wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if trials <= 0:
        raise ValueError("trials must be positive")
    rate = successes / trials
    denominator = 1.0 + z * z / trials
    center = (rate + z * z / (2.0 * trials)) / denominator
    margin = z * math.sqrt(rate * (1.0 - rate) / trials + z * z / (4.0 * trials * trials))
    margin /= denominator
    return center - margin, center + margin


def audit(results_csv: Path) -> dict:
    with results_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    required = {"task_id", "task", "language", "episode_idx", "success"}
    if rows and not required.issubset(rows[0]):
        missing_columns = sorted(required - set(rows[0]))
        raise ValueError(f"Missing required columns: {missing_columns}")

    parsed: list[dict] = []
    duplicate_keys: list[list[int]] = []
    seen: set[tuple[int, int]] = set()
    for row in rows:
        task_id = int(row["task_id"])
        episode_idx = int(row["episode_idx"])
        key = (task_id, episode_idx)
        if key in seen:
            duplicate_keys.append([task_id, episode_idx])
        seen.add(key)
        parsed.append(
            {
                "task_id": task_id,
                "episode_idx": episode_idx,
                "task": row["task"],
                "language": row["language"],
                "success": _parse_success(row["success"]),
            }
        )

    expected_keys = {
        (task_id, episode_idx)
        for task_id in range(EXPECTED_TASKS)
        for episode_idx in range(EXPECTED_TRIALS_PER_TASK)
    }
    missing_keys = sorted(expected_keys - seen)
    unexpected_keys = sorted(seen - expected_keys)

    per_task = []
    for task_id in range(EXPECTED_TASKS):
        task_rows = [row for row in parsed if row["task_id"] == task_id]
        successes = sum(row["success"] for row in task_rows)
        entry = {
            "task_id": task_id,
            "episodes": len(task_rows),
            "successes": successes,
            "success_rate": successes / len(task_rows) if task_rows else None,
        }
        if task_rows:
            entry["task"] = task_rows[0]["task"]
            entry["language"] = task_rows[0]["language"]
        per_task.append(entry)

    successes = sum(row["success"] for row in parsed)
    episodes = len(parsed)
    complete = (
        episodes == EXPECTED_TASKS * EXPECTED_TRIALS_PER_TASK
        and not duplicate_keys
        and not missing_keys
        and not unexpected_keys
    )
    comparison = None
    if episodes:
        low, high = _wilson_interval(successes, episodes)
        comparison = {
            "local_success_rate": successes / episodes,
            "local_wilson_95_ci": [low, high],
            "paper_success_rate": PAPER_SUCCESS_RATE,
            "paper_training_seed_sd": PAPER_TRAINING_SEED_SD,
            "difference_percentage_points": 100.0 * (successes / episodes - PAPER_SUCCESS_RATE),
            "paper_rate_inside_local_wilson_95_ci": low <= PAPER_SUCCESS_RATE <= high,
            "interpretation_caveat": (
                "The paper value is a three-training-seed mean; this run evaluates one "
                "released checkpoint, so the comparison is not a like-for-like seed average."
            ),
        }

    return {
        "schema_version": 1,
        "source": str(results_csv),
        "expected": {
            "tasks": EXPECTED_TASKS,
            "trials_per_task": EXPECTED_TRIALS_PER_TASK,
            "episodes": EXPECTED_TASKS * EXPECTED_TRIALS_PER_TASK,
        },
        "observed": {"episodes": episodes, "successes": successes},
        "complete_and_unique": complete,
        "duplicate_keys": duplicate_keys,
        "missing_key_count": len(missing_keys),
        "missing_keys": [list(key) for key in missing_keys],
        "unexpected_keys": [list(key) for key in unexpected_keys],
        "per_task": per_task,
        "paper_comparison": comparison,
    }


def _markdown(report: dict) -> str:
    lines = [
        "# Official LIBERO-Goal clean audit",
        "",
        f"- Cohort complete and unique: **{report['complete_and_unique']}**",
        f"- Episodes: {report['observed']['episodes']}/{report['expected']['episodes']}",
        f"- Successes: {report['observed']['successes']}",
    ]
    comparison = report["paper_comparison"]
    if comparison is not None:
        rate = 100.0 * comparison["local_success_rate"]
        low, high = (100.0 * value for value in comparison["local_wilson_95_ci"])
        lines.extend(
            [
                f"- Local success rate: {rate:.1f}% (Wilson 95% CI {low:.1f}--{high:.1f}%)",
                "- OpenVLA paper LIBERO-Goal: 79.2 +/- 1.0% "
                "(mean +/- SD across three training seeds)",
                f"- Difference: {comparison['difference_percentage_points']:+.1f} percentage points",
            ]
        )
    lines.extend(["", "| Task | Episodes | Successes | Success rate |", "|---:|---:|---:|---:|"])
    for row in report["per_task"]:
        rate = "--" if row["success_rate"] is None else f"{100.0 * row['success_rate']:.1f}%"
        lines.append(
            f"| {row['task_id']} | {row['episodes']} | {row['successes']} | {rate} |"
        )
    lines.extend(
        [
            "",
            "> The paper result averages three independently trained models. The local result is",
            "> a 500-rollout estimate for one released checkpoint and is not an exact reproduction",
            "> of that across-training-seed statistic.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results_csv", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    report = audit(args.results_csv)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.json_out:
        args.json_out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    if args.markdown_out:
        args.markdown_out.write_text(_markdown(report), encoding="utf-8")
    if args.require_complete and not report["complete_and_unique"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
