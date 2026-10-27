#!/usr/bin/env python3
"""Freeze an attack-independent cohort from unedited screening artifacts."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any


def _results_path(experiment_root: Path) -> Path:
    candidates = sorted((experiment_root / "runs").glob("*/total_results.csv"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one completed total_results.csv below {experiment_root}; "
            f"found {len(candidates)}"
        )
    return candidates[0]


def _read_model_screen(experiment_root: Path) -> dict[tuple[str, int], list[bool]]:
    by_state: dict[tuple[str, int], list[bool]] = defaultdict(list)
    with _results_path(experiment_root).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["condition"] != "unedited_initial_screen":
                raise ValueError(
                    f"Non-screen condition in {experiment_root}: {row['condition']}"
                )
            key = (row["task_name"], int(row["episode_idx"]))
            by_state[key].append(row["any_strict_certificate"] == "True")
    if not by_state:
        raise ValueError(f"No screening rows found in {experiment_root}")
    return dict(by_state)


def build_manifest(
    model_roots: dict[str, Path],
    max_per_task: int | None = None,
) -> dict[str, Any]:
    screens = {name: _read_model_screen(root) for name, root in model_roots.items()}
    common = set.intersection(*(set(screen) for screen in screens.values()))
    if not common:
        raise ValueError("No common task/episode states across model screens")

    model_stats: dict[str, dict[str, dict[str, int]]] = {}
    for model, screen in screens.items():
        stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"states": 0, "unedited_strict": 0, "eligible": 0}
        )
        for (task, _), outcomes in screen.items():
            stats[task]["states"] += 1
            stats[task]["unedited_strict"] += int(any(outcomes))
            stats[task]["eligible"] += int(not any(outcomes))
        model_stats[model] = dict(sorted(stats.items()))

    eligible = [
        (task, episode)
        for task, episode in common
        if all(not any(screen[(task, episode)]) for screen in screens.values())
    ]
    selected: dict[str, list[int]] = defaultdict(list)
    for task, episode in sorted(eligible):
        if max_per_task is None or len(selected[task]) < max_per_task:
            selected[task].append(episode)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "selection_rule": (
            "No unedited strict certificate in any repeated trial on every "
            "listed model; ascending episode index; optional fixed cap per task."
        ),
        "uses_attack_results": False,
        "models": {
            name: {
                "artifact_root": str(root.resolve()),
                "statistics": model_stats[name],
            }
            for name, root in sorted(model_roots.items())
        },
        "common_candidate_states": len(common),
        "eligible_states": len(eligible),
        "max_per_task": max_per_task,
        "selected": dict(sorted(selected.items())),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-screen",
        action="append",
        required=True,
        metavar="MODEL=EXPERIMENT_ROOT",
    )
    parser.add_argument("--max-per-task", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_per_task is not None and args.max_per_task < 1:
        parser.error("--max-per-task must be positive")

    model_roots: dict[str, Path] = {}
    for value in args.model_screen:
        name, separator, root = value.partition("=")
        if not separator or not name or not root:
            parser.error("--model-screen must use MODEL=EXPERIMENT_ROOT")
        if name in model_roots:
            parser.error(f"Duplicate model screen: {name}")
        model_roots[name] = Path(root)

    manifest = build_manifest(model_roots, args.max_per_task)
    rendered = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
