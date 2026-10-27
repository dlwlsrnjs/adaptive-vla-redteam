#!/usr/bin/env python3
"""Compare two completed experiment roots at result and trajectory level."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _single_run_root(experiment_root: Path) -> Path:
    candidates = sorted((experiment_root / "runs").glob("*/total_results.csv"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one completed run below {experiment_root}, found {len(candidates)}"
        )
    return candidates[0].parent


def _case_key(case_dir: Path) -> str:
    prefix, separator, suffix = case_dir.name.partition("-")
    if not separator or not prefix.isdigit():
        raise ValueError(f"Unexpected case directory name: {case_dir.name}")
    return suffix


def _csv_rows(path: Path, ignored: set[str] | None = None) -> list[dict[str, str]]:
    ignored = ignored or set()
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            {key: value for key, value in row.items() if key not in ignored}
            for row in csv.DictReader(handle)
        ]


def _array_digest(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode())
    digest.update(str(contiguous.shape).encode())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _npz_signature(path: Path) -> dict[str, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as archive:
        return {
            key: {
                "shape": list(archive[key].shape),
                "dtype": str(archive[key].dtype),
                "sha256": _array_digest(archive[key]),
            }
            for key in sorted(archive.files)
        }


def _trajectory_signatures(case_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    trajectory_dir = case_dir / "trajectories"
    return {
        path.name: _npz_signature(path)
        for path in sorted(trajectory_dir.glob("trajectory_*.npz"))
    }


def compare(left_root: Path, right_root: Path) -> dict[str, Any]:
    left_run = _single_run_root(left_root)
    right_run = _single_run_root(right_root)
    left_cases = {_case_key(path): path for path in left_run.iterdir() if path.is_dir()}
    right_cases = {_case_key(path): path for path in right_run.iterdir() if path.is_dir()}

    case_names_match = left_cases.keys() == right_cases.keys()
    case_reports = []
    for name in sorted(left_cases.keys() & right_cases.keys()):
        left_case = left_cases[name]
        right_case = right_cases[name]
        iteration_match = _csv_rows(left_case / "iterations.csv") == _csv_rows(
            right_case / "iterations.csv"
        )
        result_match = _csv_rows(
            left_case / "results.csv", {"output_dir"}
        ) == _csv_rows(right_case / "results.csv", {"output_dir"})
        trajectory_match = _trajectory_signatures(left_case) == _trajectory_signatures(
            right_case
        )
        case_reports.append(
            {
                "case": name,
                "iteration_csv_exact": iteration_match,
                "result_csv_exact": result_match,
                "trajectory_arrays_exact": trajectory_match,
            }
        )

    total_results_match = _csv_rows(
        left_run / "total_results.csv", {"output_dir"}
    ) == _csv_rows(right_run / "total_results.csv", {"output_dir"})
    all_exact = (
        case_names_match
        and total_results_match
        and all(
            report["iteration_csv_exact"]
            and report["result_csv_exact"]
            and report["trajectory_arrays_exact"]
            for report in case_reports
        )
    )
    return {
        "left": str(left_root.resolve()),
        "right": str(right_root.resolve()),
        "case_names_match": case_names_match,
        "total_results_exact": total_results_match,
        "all_exact": all_exact,
        "cases": case_reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = compare(args.left, args.right)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
