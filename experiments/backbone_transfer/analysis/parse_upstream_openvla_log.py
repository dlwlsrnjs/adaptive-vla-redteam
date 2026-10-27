#!/usr/bin/env python3
"""Convert the unmodified upstream OpenVLA LIBERO log into a strict CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


TASK_PREFIX = "Task: "
SUCCESS_PREFIX = "Success: "


def parse(log_path: Path) -> list[dict]:
    rows: list[dict] = []
    current_language = None
    task_languages: list[str] = []
    per_task_episodes: dict[str, int] = {}
    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith(TASK_PREFIX):
            current_language = line[len(TASK_PREFIX) :]
            if current_language not in task_languages:
                task_languages.append(current_language)
            continue
        if not line.startswith(SUCCESS_PREFIX):
            continue
        if current_language is None:
            raise ValueError("Success line appeared before a task line")
        value = line[len(SUCCESS_PREFIX) :]
        if value not in {"True", "False"}:
            raise ValueError(f"Invalid success value: {value!r}")
        episode_idx = per_task_episodes.get(current_language, 0)
        rows.append(
            {
                "task_id": task_languages.index(current_language),
                "task": current_language.lower().replace(" ", "_"),
                "language": current_language,
                "episode_idx": episode_idx,
                "success": value,
            }
        )
        per_task_episodes[current_language] = episode_idx + 1
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log_path", type=Path)
    parser.add_argument("--csv-out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    args = parser.parse_args()

    rows = parse(args.log_path)
    with args.csv_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        "schema_version": 1,
        "source_log": str(args.log_path),
        "episodes": len(rows),
        "successes": sum(row["success"] == "True" for row in rows),
        "tasks": len({row["task_id"] for row in rows}),
    }
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
