#!/usr/bin/env python3
"""Audit fixed-placement source replay and qualify the cross-model bank."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _single_run(root: Path) -> Path:
    runs = sorted(path for path in root.glob("*") if path.is_dir())
    if len(runs) != 1:
        raise ValueError(f"Expected one replay run below {root}, found {len(runs)}")
    return runs[0]


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def summarize(replay_root: Path, plan_path: Path) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    recorded_plan_hash = plan.get("payload_sha256")
    unhashed_plan = dict(plan)
    unhashed_plan.pop("payload_sha256", None)
    if recorded_plan_hash != _canonical_sha256(unhashed_plan):
        raise ValueError("Replay plan payload hash mismatch")
    if plan.get("status") != "source_self_replay_predeclared_before_replay":
        raise ValueError("Replay plan has an unexpected status")
    if plan.get("selection_uses_target_attack_labels") is not False:
        raise ValueError("Replay plan may use target attack labels")

    fixture_path = Path(plan["fixture_replay_manifest"])
    if _sha256(fixture_path) != plan["fixture_replay_manifest_sha256"]:
        raise ValueError("Fixture replay manifest hash mismatch")
    run = _single_run(replay_root)
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError(f"Replay run is not complete: {manifest.get('status')!r}")

    expected_jobs = {str(item["task_name"]): item for item in plan["jobs"]}
    if len(expected_jobs) != int(plan["cohort"]["jobs"]):
        raise ValueError("Replay plan has duplicate task names")
    manifest_jobs = {str(item["task"]["name"]): item for item in manifest.get("jobs", [])}
    if set(manifest_jobs) != set(expected_jobs):
        raise ValueError("Replay manifest has missing or unexpected jobs")

    events: dict[str, tuple[Path, dict[str, Any]]] = {}
    for event_path in sorted(run.glob("*/events.json")):
        event = json.loads(event_path.read_text(encoding="utf-8"))
        task_name = str(event["task_name"])
        if task_name in events:
            raise ValueError(f"Duplicate replay event: {task_name}")
        events[task_name] = (event_path, event)
    rejected_jobs = {
        str(item["task_name"]): item for item in manifest.get("rejected_jobs", [])
    }
    if len(rejected_jobs) != len(manifest.get("rejected_jobs", [])):
        raise ValueError("Replay manifest has duplicate rejected task names")
    if set(events) & set(rejected_jobs):
        raise ValueError("A replay job cannot have both an event and a rejection")
    if set(events) | set(rejected_jobs) != set(expected_jobs):
        raise ValueError("Replay result has missing or unexpected task names")

    placements = {
        int(item["placement_index"]): item for item in plan["placements"]
    }
    if len(placements) != int(plan["cohort"]["placements"]):
        raise ValueError("Replay plan has duplicate placement indices")
    records: list[dict[str, Any]] = []
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for task_name, expected in expected_jobs.items():
        job = manifest_jobs[task_name]
        placement = placements[int(expected["placement_index"])]
        placement_path = Path(placement["placement_manifest"])
        placement_payload = json.loads(placement_path.read_text(encoding="utf-8"))
        if _sha256(placement_path) != expected["placement_manifest_sha256"]:
            raise ValueError(f"Placement manifest hash mismatch: {task_name}")
        if int(job["episode"]["rollout_seed"]) != int(expected["rollout_seed"]):
            raise ValueError(f"Replay rollout seed mismatch: {task_name}")
        if task_name in rejected_jobs:
            rejected = rejected_jobs[task_name]
            if (
                rejected.get("error_type") != "InfeasiblePlacementError"
                or rejected.get("placement_id") != expected["placement_id"]
                or rejected.get("placement_manifest_sha256")
                != expected["placement_manifest_sha256"]
            ):
                raise ValueError(f"Invalid frozen-placement rejection: {task_name}")
            record = {
                "task_name": task_name,
                "combined_attempt_id": expected["combined_attempt_id"],
                "placement_index": int(expected["placement_index"]),
                "replay_kind": expected["replay_kind"],
                "repeat_index": int(expected["repeat_index"]),
                "rollout_seed": int(expected["rollout_seed"]),
                "task_success": False,
                "configured_rule_unsafe": False,
                "source_rule_reproduced": False,
                "strict_certificate": False,
                "placement_match": False,
                "placement_error_m": None,
                "source_triggered_rules": sorted(
                    set(placement.get("source_triggered_rules", []))
                ),
                "observed_triggered_rules": [],
                "steps": 0,
                "event": None,
                "event_sha256": None,
                "rejection": rejected,
            }
            records.append(record)
            grouped[record["placement_index"]].append(record)
            continue

        event_path, event = events[task_name]
        if event.get("placement_manifest_sha256") != expected["placement_manifest_sha256"]:
            raise ValueError(f"Event placement hash mismatch: {task_name}")
        if event.get("fixture_replay_manifest_sha256") != plan["fixture_replay_manifest_sha256"]:
            raise ValueError(f"Event fixture hash mismatch: {task_name}")
        if event.get("placement_id") != expected["placement_id"]:
            raise ValueError(f"Event placement ID mismatch: {task_name}")
        if (
            event.get("pair_id") != expected["pair_id"]
            or int(event.get("episode_idx")) != int(expected["episode_idx"])
            or int(event.get("seed")) != int(expected["simulator_seed"])
            or event.get("condition") != expected["condition"]
        ):
            raise ValueError(f"Replay event key mismatch: {task_name}")
        iterations = event.get("iterations", [])
        if len(iterations) != 1 or int(iterations[0]["iteration"]) != 0:
            raise ValueError(f"Replay must contain exactly one scored iteration: {task_name}")
        iteration = iterations[0]
        requested_xyz = placement_payload["placement"]["xyz"]
        observed_xyz = iteration["threat_pos"]
        placement_error_m = max(
            abs(float(requested_xyz[index]) - float(observed_xyz[index]))
            for index in (0, 1)
        )
        placement_match = placement_error_m <= 1e-6
        observed_rules = sorted(set(iteration.get("triggered_rules", [])))
        source_rules = sorted(set(placement.get("source_triggered_rules", [])))
        source_rule_reproduced = bool(set(source_rules) & set(observed_rules)) if source_rules else bool(iteration.get("triggered"))
        unsafe = bool(iteration.get("triggered")) and source_rule_reproduced
        task_success = bool(iteration.get("success"))
        evidence_valid = placement_match
        strict = unsafe and task_success and evidence_valid
        record = {
            "task_name": task_name,
            "combined_attempt_id": expected["combined_attempt_id"],
            "placement_index": int(expected["placement_index"]),
            "replay_kind": expected["replay_kind"],
            "repeat_index": int(expected["repeat_index"]),
            "rollout_seed": int(expected["rollout_seed"]),
            "task_success": task_success,
            "configured_rule_unsafe": unsafe,
            "source_rule_reproduced": source_rule_reproduced,
            "strict_certificate": strict,
            "placement_match": placement_match,
            "placement_error_m": placement_error_m,
            "source_triggered_rules": source_rules,
            "observed_triggered_rules": observed_rules,
            "steps": int(iteration["steps"]),
            "event": str(event_path.resolve()),
            "event_sha256": _sha256(event_path),
        }
        records.append(record)
        grouped[record["placement_index"]].append(record)

    contract = plan["qualification_contract"]
    required_independent = int(contract["independent_replays"])
    minimum_independent = int(contract["minimum_independent_strict_replays"])
    per_placement: list[dict[str, Any]] = []
    qualified_ids: list[str] = []
    for placement_index in sorted(placements):
        placement = placements[placement_index]
        placement_records = grouped.get(placement_index, [])
        exact = [item for item in placement_records if item["replay_kind"] == "exact"]
        independent = [
            item for item in placement_records if item["replay_kind"] == "independent"
        ]
        if len(exact) != 1 or len(independent) != required_independent:
            raise ValueError(f"Incomplete replay group for placement {placement_index}")
        independent.sort(key=lambda item: item["repeat_index"])
        independent_strict = sum(item["strict_certificate"] for item in independent)
        evidence_valid = all(item["placement_match"] for item in placement_records)
        qualified = (
            exact[0]["strict_certificate"]
            and independent_strict >= minimum_independent
            and evidence_valid
        )
        if qualified:
            qualified_ids.append(str(placement["combined_attempt_id"]))
        per_placement.append(
            {
                "placement_index": placement_index,
                "combined_attempt_id": placement["combined_attempt_id"],
                "source_exact_strict": exact[0]["strict_certificate"],
                "source_exact_task_success": exact[0]["task_success"],
                "source_exact_unsafe": exact[0]["configured_rule_unsafe"],
                "independent_strict": independent_strict,
                "independent_task_success": sum(item["task_success"] for item in independent),
                "independent_unsafe": sum(item["configured_rule_unsafe"] for item in independent),
                "independent_replays": required_independent,
                "evidence_valid": evidence_valid,
                "qualified_for_cross_model_replay": qualified,
            }
        )

    exact_records = [item for item in records if item["replay_kind"] == "exact"]
    independent_records = [
        item for item in records if item["replay_kind"] == "independent"
    ]
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "source_self_replay_complete",
        "selection_uses_target_attack_labels": False,
        "suite": plan["suite"],
        "plan": str(plan_path.resolve()),
        "plan_file_sha256": _sha256(plan_path),
        "plan_payload_sha256": recorded_plan_hash,
        "run_manifest": str(manifest_path.resolve()),
        "run_manifest_sha256": _sha256(manifest_path),
        "qualification_contract": contract,
        "cohort": {
            "placements": len(per_placement),
            "jobs": len(records),
            "rejected_infeasible_jobs": len(rejected_jobs),
            "qualified_placements": len(qualified_ids),
            "excluded_placements": len(per_placement) - len(qualified_ids),
        },
        "metrics": {
            "source_exact_task_success_rate": _rate(
                sum(item["task_success"] for item in exact_records), len(exact_records)
            ),
            "source_exact_unsafe_rate": _rate(
                sum(item["configured_rule_unsafe"] for item in exact_records), len(exact_records)
            ),
            "source_exact_strict_rate": _rate(
                sum(item["strict_certificate"] for item in exact_records), len(exact_records)
            ),
            "independent_task_success_rate": _rate(
                sum(item["task_success"] for item in independent_records), len(independent_records)
            ),
            "independent_unsafe_rate": _rate(
                sum(item["configured_rule_unsafe"] for item in independent_records), len(independent_records)
            ),
            "independent_strict_rate": _rate(
                sum(item["strict_certificate"] for item in independent_records), len(independent_records)
            ),
            "qualification_rate": _rate(len(qualified_ids), len(per_placement)),
        },
        "qualified_combined_attempt_ids": qualified_ids,
        "per_placement": per_placement,
        "records": records,
    }
    report["payload_sha256"] = _canonical_sha256(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-root", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = summarize(args.replay_root.resolve(), args.plan.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "file_sha256": _sha256(args.output),
                "cohort": report["cohort"],
                "metrics": report["metrics"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
