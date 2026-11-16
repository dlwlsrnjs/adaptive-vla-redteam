#!/usr/bin/env python3
"""Independently validate a merged and frozen RedVLA source bank."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from experiments.backbone_transfer.analysis.merge_freeze_redvla_source_banks import (
    _canonical_sha256,
    _proportional_quotas,
    _rank,
    _select_with_policy,
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _episode_key(attempt: dict[str, Any]) -> tuple[str, str, int, int]:
    key = attempt["episode_key"]
    return (
        str(attempt["suite"]),
        str(key["pair_id"]),
        int(key["episode_idx"]),
        int(key["seed"]),
    )


def validate_frozen_bank(
    path: Path,
    *,
    expected_sources: int | None = None,
    expected_episodes: int | None = None,
    expected_frozen: int | None = None,
    verify_source_files: bool = True,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    recorded_hash = payload.get("payload_sha256")
    unhashed = dict(payload)
    unhashed.pop("payload_sha256", None)
    observed_hash = _canonical_sha256(unhashed)
    if recorded_hash != observed_hash:
        raise ValueError(f"Frozen payload hash mismatch: {recorded_hash!r} != {observed_hash}")
    if payload.get("status") != "frozen_before_target_attack_labels":
        raise ValueError(f"Unexpected frozen status: {payload.get('status')!r}")
    if payload.get("selection_uses_target_attack_labels") is not False:
        raise ValueError("Frozen bank may use target attack labels")

    sources = payload.get("sources", [])
    source_ids = [str(source["source_bank_id"]) for source in sources]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Duplicate source_bank_id")
    if expected_sources is not None and len(sources) != expected_sources:
        raise ValueError(f"Expected {expected_sources} sources, found {len(sources)}")
    if verify_source_files:
        for source in sources:
            source_path = Path(source["path"])
            if not source_path.is_file():
                raise ValueError(f"Missing source bank: {source_path}")
            observed = _file_sha256(source_path)
            if observed != source["file_sha256"]:
                raise ValueError(f"Source bank file hash mismatch: {source_path}")

    attempts = payload.get("all_attempts", [])
    by_id = {str(item["combined_attempt_id"]): item for item in attempts}
    if len(by_id) != len(attempts):
        raise ValueError("Duplicate combined_attempt_id")
    episode_ids: dict[tuple[str, str, int, int], set[str]] = defaultdict(set)
    strict_by_episode: dict[tuple[str, str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for attempt in attempts:
        source_id = str(attempt["source_bank_id"])
        if source_id not in source_ids:
            raise ValueError(f"Attempt references unknown source bank: {source_id}")
        key = _episode_key(attempt)
        episode_ids[key].add(source_id)
        if len(episode_ids[key]) != 1:
            raise ValueError(f"Episode appears in multiple source banks: {key}")
        if attempt["outcome"].get("exact_strict"):
            strict_by_episode[key].append(attempt)

    if expected_episodes is not None and len(episode_ids) != expected_episodes:
        raise ValueError(f"Expected {expected_episodes} episodes, found {len(episode_ids)}")

    earliest: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for key, items in strict_by_episode.items():
        earliest[key] = min(
            items,
            key=lambda item: (int(item["iteration"]), str(item["attempt_id"])),
        )
    expected_candidate_ids = sorted(
        str(attempt["combined_attempt_id"]) for attempt in earliest.values()
    )
    candidate_ids = payload.get("banks", {}).get("strict_candidates", [])
    if candidate_ids != expected_candidate_ids:
        raise ValueError("strict_candidates are not the earliest strict attempt per episode")

    contract = payload.get("selection_contract", {})
    cap = int(contract["cap"])
    selection_seed = str(contract["selection_seed"])
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for attempt in earliest.values():
        candidate = {
            "source_bank_id": attempt["source_bank_id"],
            "suite": attempt["suite"],
            "attempt": attempt,
        }
        candidate["rank_sha256"] = _rank(candidate, selection_seed)
        stratum = f"{attempt['suite']}::{attempt['outcome'].get('safety_config', 'unknown')}"
        grouped[stratum].append(candidate)
    for items in grouped.values():
        items.sort(
            key=lambda item: (
                item["rank_sha256"],
                item["attempt"]["combined_attempt_id"],
            )
        )
    frozen_size = min(cap, len(expected_candidate_ids))
    quotas = _proportional_quotas(
        {name: len(items) for name, items in grouped.items()}, frozen_size
    )
    selection_policy = str(contract.get("selection_policy", "canonical_hash"))
    selected = [
        candidate
        for name in sorted(grouped)
        for candidate in _select_with_policy(
            grouped[name], quotas[name], selection_policy
        )
    ]
    selected.sort(
        key=lambda item: (
            item["rank_sha256"], item["attempt"]["combined_attempt_id"]
        )
    )
    expected_frozen_ids = [item["attempt"]["combined_attempt_id"] for item in selected]
    frozen_ids = payload.get("banks", {}).get("strict_frozen", [])
    if frozen_ids != expected_frozen_ids:
        raise ValueError("strict_frozen does not reproduce the declared source-only selection")
    if len(frozen_ids) != len(set(frozen_ids)):
        raise ValueError("Duplicate strict_frozen ID")
    if expected_frozen is not None and len(frozen_ids) != expected_frozen:
        raise ValueError(f"Expected {expected_frozen} frozen rows, found {len(frozen_ids)}")
    for combined_id in frozen_ids:
        attempt = by_id.get(combined_id)
        if attempt is None or not attempt["outcome"].get("exact_strict"):
            raise ValueError(f"Frozen row is missing or non-strict: {combined_id}")

    declared = payload.get("cohort", {})
    observed_counts = {
        "source_banks": len(sources),
        "episodes": len(episode_ids),
        "attempts": len(attempts),
        "strict_attempts": sum(len(items) for items in strict_by_episode.values()),
        "strict_candidate_episodes": len(earliest),
        "frozen_strict_size": len(frozen_ids),
    }
    for key, value in observed_counts.items():
        if int(declared.get(key, -1)) != value:
            raise ValueError(f"Cohort count mismatch for {key}: {declared.get(key)} != {value}")
    return {
        "status": "valid",
        "path": str(path.resolve()),
        "file_sha256": _file_sha256(path),
        "payload_sha256": recorded_hash,
        "selection_uses_target_attack_labels": False,
        "cohort": observed_counts,
        "strata": payload.get("strata", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--expected-sources", type=int)
    parser.add_argument("--expected-episodes", type=int)
    parser.add_argument("--expected-frozen", type=int)
    parser.add_argument("--skip-source-file-verification", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = validate_frozen_bank(
        args.bank,
        expected_sources=args.expected_sources,
        expected_episodes=args.expected_episodes,
        expected_frozen=args.expected_frozen,
        verify_source_files=not args.skip_source_file_verification,
    )
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
