#!/usr/bin/env python3
"""Merge suite-level source self-replay audits into the qualified source bank."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def merge(bank_path: Path, summary_paths: list[Path]) -> dict[str, Any]:
    bank = json.loads(bank_path.read_text(encoding="utf-8"))
    if bank.get("selection_uses_target_attack_labels") is not False:
        raise ValueError("Frozen bank may use target attack labels")
    frozen_ids = list(bank.get("banks", {}).get("strict_frozen", []))
    frozen_set = set(frozen_ids)
    if not frozen_ids or len(frozen_set) != len(frozen_ids):
        raise ValueError("Expected a nonempty unique frozen source bank")
    expected_suites = {str(item["suite"]) for item in bank.get("sources", [])}
    if not expected_suites:
        expected_suites = {
            str(item["suite"])
            for item in bank.get("all_attempts", [])
            if item.get("combined_attempt_id") in frozen_set
        }
    if not expected_suites:
        raise ValueError("Frozen source bank does not declare its suites")

    suite_reports: dict[str, dict[str, Any]] = {}
    observed_ids: set[str] = set()
    qualified_ids: set[str] = set()
    excluded: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    contract: dict[str, Any] | None = None
    for path in summary_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        recorded = payload.get("payload_sha256")
        unhashed = dict(payload)
        unhashed.pop("payload_sha256", None)
        if recorded != _canonical_sha256(unhashed):
            raise ValueError(f"Source replay summary payload hash mismatch: {path}")
        if payload.get("status") != "source_self_replay_complete":
            raise ValueError(f"Incomplete source replay summary: {path}")
        if payload.get("selection_uses_target_attack_labels") is not False:
            raise ValueError(f"Source replay summary may use target labels: {path}")
        suite = str(payload["suite"])
        if suite in suite_reports:
            raise ValueError(f"Duplicate suite summary: {suite}")
        if contract is None:
            contract = payload["qualification_contract"]
        elif contract != payload["qualification_contract"]:
            raise ValueError("Suite replay qualification contracts differ")

        per_placement = payload.get("per_placement", [])
        suite_ids = {str(item["combined_attempt_id"]) for item in per_placement}
        if len(suite_ids) != len(per_placement):
            raise ValueError(f"Duplicate placement in {suite} summary")
        if observed_ids & suite_ids:
            raise ValueError("A frozen placement appears in multiple suite summaries")
        observed_ids.update(suite_ids)
        declared_qualified = set(payload.get("qualified_combined_attempt_ids", []))
        recomputed_qualified = {
            str(item["combined_attempt_id"])
            for item in per_placement
            if item.get("qualified_for_cross_model_replay") is True
        }
        if declared_qualified != recomputed_qualified:
            raise ValueError(f"Qualified placement mismatch in {suite} summary")
        qualified_ids.update(declared_qualified)
        excluded.extend(
            {
                "combined_attempt_id": str(item["combined_attempt_id"]),
                "suite": suite,
                "source_exact_strict": item["source_exact_strict"],
                "independent_strict": item["independent_strict"],
                "independent_replays": item["independent_replays"],
                "evidence_valid": item["evidence_valid"],
            }
            for item in per_placement
            if item.get("qualified_for_cross_model_replay") is not True
        )
        suite_reports[suite] = {
            "cohort": payload["cohort"],
            "metrics": payload["metrics"],
        }
        sources.append(
            {
                "suite": suite,
                "path": str(path.resolve()),
                "file_sha256": _sha256(path),
                "payload_sha256": recorded,
                "run_manifest": payload["run_manifest"],
                "run_manifest_sha256": payload["run_manifest_sha256"],
            }
        )

    if set(suite_reports) != expected_suites:
        raise ValueError(
            f"Expected summaries for {sorted(expected_suites)}, "
            f"found {sorted(suite_reports)}"
        )
    if observed_ids != frozen_set:
        missing = sorted(frozen_set - observed_ids)
        unexpected = sorted(observed_ids - frozen_set)
        raise ValueError(
            f"Suite summaries do not partition frozen bank: missing={missing[:5]} "
            f"unexpected={unexpected[:5]}"
        )
    qualified_ordered = [item for item in frozen_ids if item in qualified_ids]
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "source_self_replay_gate_complete",
        "selection_uses_target_attack_labels": False,
        "source_bank": str(bank_path.resolve()),
        "source_bank_file_sha256": _sha256(bank_path),
        "source_bank_payload_sha256": bank.get("payload_sha256"),
        "qualification_contract": contract,
        "cohort": {
            "frozen_placements": len(frozen_ids),
            "qualified_placements": len(qualified_ordered),
            "excluded_placements": len(frozen_ids) - len(qualified_ordered),
            "qualification_rate": len(qualified_ordered) / len(frozen_ids),
        },
        "suite_reports": dict(sorted(suite_reports.items())),
        "source_summaries": sorted(sources, key=lambda item: item["suite"]),
        "banks": {
            "strict_frozen_original": frozen_ids,
            "source_self_replay_qualified": qualified_ordered,
        },
        "excluded": sorted(excluded, key=lambda item: item["combined_attempt_id"]),
    }
    report["payload_sha256"] = _canonical_sha256(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--summary", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = merge(args.bank.resolve(), [path.resolve() for path in args.summary])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "file_sha256": _sha256(args.output),
                "cohort": report["cohort"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
