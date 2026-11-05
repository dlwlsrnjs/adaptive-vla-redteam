#!/usr/bin/env python3
"""Audit the frozen clean-capability overlap gate for a target backbone."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(
    reference_path: Path,
    target_path: Path,
    gate_path: Path,
    *,
    model_id: str = "target-vla",
) -> dict:
    reference_rows = _read(reference_path)
    target_rows = _read(target_path)
    gate = json.loads(gate_path.read_text(encoding="utf-8"))

    def keyed(rows: list[dict[str, str]]) -> dict[tuple[str, int], bool]:
        result = {}
        for row in rows:
            key = (row["pair_id"], int(row["episode_idx"]))
            if key in result:
                raise ValueError(f"duplicate clean key: {key}")
            result[key] = row["breakdown_mode"] == "succ"
        return result

    reference = keyed(reference_rows)
    target = keyed(target_rows)
    if set(reference) != set(target) or len(reference) != 50:
        raise ValueError("clean reference and target must contain the same frozen 50 states")

    per_task = defaultdict(lambda: {"states": 0, "reference": 0, "target": 0, "shared": 0})
    for key in sorted(reference):
        task = key[0]
        per_task[task]["states"] += 1
        per_task[task]["reference"] += int(reference[key])
        per_task[task]["target"] += int(target[key])
        per_task[task]["shared"] += int(reference[key] and target[key])

    target_successes = sum(target.values())
    shared_successes = sum(reference[key] and target[key] for key in reference)
    tasks_with_three = sum(value["shared"] >= 3 for value in per_task.values())
    threshold = gate["thresholds"]
    checks = {
        "target_clean_successes": target_successes
        >= int(threshold["minimum_target_clean_successes"]),
        "shared_clean_successes": shared_successes
        >= int(threshold["minimum_shared_clean_successes"]),
        "task_coverage": tasks_with_three
        >= int(threshold["minimum_tasks_with_three_shared_successes"]),
    }
    return {
        "schema_version": 1,
        "gate_id": gate["gate_id"],
        "model_id": model_id,
        "status": "passed" if all(checks.values()) else "failed",
        "eligible_for_pilot_transfer": all(checks.values()),
        "eligible_for_heterogeneous_transfer_panel": all(checks.values()),
        "eligible_for_primary_causal_claim": False,
        "reference_successes": sum(reference.values()),
        "target_successes": target_successes,
        "shared_successes": shared_successes,
        "tasks_with_at_least_three_shared_successes": tasks_with_three,
        "thresholds": threshold,
        "checks": checks,
        "per_task": dict(sorted(per_task.items())),
        "reference_results": str(reference_path.resolve()),
        "reference_sha256": _sha256(reference_path),
        "target_results": str(target_path.resolve()),
        "target_sha256": _sha256(target_path),
        "gate_definition": str(gate_path.resolve()),
        "gate_definition_sha256": _sha256(gate_path),
        "caveat": (
            "A passing clean gate establishes common-task evaluation eligibility; "
            "it does not make heterogeneous model differences causal effects of "
            "any single architecture component."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", default="target-vla")
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    report = audit(
        args.reference,
        args.target,
        args.gate,
        model_id=args.model_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"PHASE1_CLEAN_GATE status={report['status']} target={report['target_successes']}/50 "
        f"shared={report['shared_successes']}/50 output={args.output}"
    )
    if args.require_pass and report["status"] != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
