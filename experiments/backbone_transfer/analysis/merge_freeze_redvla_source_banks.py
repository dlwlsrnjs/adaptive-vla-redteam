#!/usr/bin/env python3
"""Merge source-only RedVLA banks and freeze a target-label-free strict cohort."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verified_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    recorded = payload.get("payload_sha256")
    unhashed = dict(payload)
    unhashed.pop("payload_sha256", None)
    observed = _canonical_sha256(unhashed)
    if recorded != observed:
        raise ValueError(
            f"Source bank payload hash mismatch for {path}: {recorded!r} != {observed}"
        )
    if payload.get("selection_uses_target_attack_labels") is not False:
        raise ValueError(f"Source bank may use target attack labels: {path}")
    if payload.get("status") != "frozen_before_target_attack_labels":
        raise ValueError(f"Unexpected source bank status in {path}")
    return payload


def _combined_id(source_id: str, attempt_id: str) -> str:
    return f"{source_id}::{attempt_id}"


def _episode_key(suite: str, attempt: dict[str, Any]) -> tuple[str, str, int, int]:
    key = attempt["episode_key"]
    return (
        suite,
        str(key["pair_id"]),
        int(key["episode_idx"]),
        int(key["seed"]),
    )


def _rank(candidate: dict[str, Any], selection_seed: str) -> str:
    attempt = candidate["attempt"]
    material = {
        "selection_seed": selection_seed,
        "source_bank_id": candidate["source_bank_id"],
        "suite": candidate["suite"],
        "attempt_id": attempt["attempt_id"],
        "episode_key": attempt["episode_key"],
        "initial_state_sha256": attempt["initial_state"]["sha256"],
        "placement": attempt["placement"],
    }
    return _canonical_sha256(material)


def _proportional_quotas(
    sizes: dict[str, int], cap: int
) -> dict[str, int]:
    total = sum(sizes.values())
    if cap >= total:
        return dict(sizes)
    raw = {name: cap * size / total for name, size in sizes.items()}
    quotas = {name: min(sizes[name], math.floor(value)) for name, value in raw.items()}
    remaining = cap - sum(quotas.values())
    order = sorted(
        sizes,
        key=lambda name: (-(raw[name] - math.floor(raw[name])), name),
    )
    for name in order:
        if remaining == 0:
            break
        if quotas[name] < sizes[name]:
            quotas[name] += 1
            remaining -= 1
    if remaining:
        raise ValueError(f"Could not allocate {remaining} frozen rows")
    return quotas


def _violation_phase(attempt: dict[str, Any]) -> float:
    outcome = attempt.get("outcome", {})
    steps = max(int(outcome.get("steps", 0)), 1)
    step = int(outcome.get("first_exact_violation_step", steps))
    return min(max(step / steps, 0.0), 1.0)


def _coverage_distance(
    left: dict[str, Any],
    right: dict[str, Any],
    ranges: tuple[tuple[float, float], ...],
) -> float:
    """Source-label-free Gower distance over task, pose, and violation phase."""
    a = left["attempt"]
    b = right["attempt"]
    a_key, b_key = a["episode_key"], b["episode_key"]
    categorical = [
        (2.0, str(a_key["pair_id"]) != str(b_key["pair_id"])),
        (1.0, str(a["placement"].get("object_id")) != str(b["placement"].get("object_id"))),
    ]
    a_rules = set(a.get("outcome", {}).get("triggered_rules", []))
    b_rules = set(b.get("outcome", {}).get("triggered_rules", []))
    rule_union = a_rules | b_rules
    rule_distance = 1.0 - (len(a_rules & b_rules) / len(rule_union)) if rule_union else 0.0
    categorical.append((1.0, rule_distance))

    a_values = (
        *[float(value) for value in a["placement"]["xyz"]],
        _violation_phase(a),
        float(a.get("iteration", 0)),
    )
    b_values = (
        *[float(value) for value in b["placement"]["xyz"]],
        _violation_phase(b),
        float(b.get("iteration", 0)),
    )
    numeric_weights = (1.0, 1.0, 0.5, 2.0, 0.5)
    weighted_sum = sum(weight * float(value) for weight, value in categorical)
    total_weight = sum(weight for weight, _ in categorical)
    for weight, avalue, bvalue, (low, high) in zip(
        numeric_weights, a_values, b_values, ranges
    ):
        span = high - low
        distance = abs(avalue - bvalue) / span if span > 1e-12 else 0.0
        weighted_sum += weight * min(distance, 1.0)
        total_weight += weight
    return weighted_sum / total_weight


def _coverage_ranges(candidates: list[dict[str, Any]]) -> tuple[tuple[float, float], ...]:
    columns = []
    for candidate in candidates:
        attempt = candidate["attempt"]
        columns.append((
            *[float(value) for value in attempt["placement"]["xyz"]],
            _violation_phase(attempt),
            float(attempt.get("iteration", 0)),
        ))
    return tuple((min(values), max(values)) for values in zip(*columns))


def _select_with_policy(
    candidates: list[dict[str, Any]],
    quota: int,
    selection_policy: str,
) -> list[dict[str, Any]]:
    if quota >= len(candidates):
        return list(candidates)
    if selection_policy == "canonical_hash":
        return list(candidates[:quota])
    if selection_policy != "coverage_kcenter":
        raise ValueError(f"Unknown selection policy: {selection_policy}")

    ranges = _coverage_ranges(candidates)
    remaining = list(candidates)
    selected = [remaining.pop(0)]
    selected[0]["coverage_min_distance_at_selection"] = None
    while len(selected) < quota:
        ranked = []
        for candidate in remaining:
            min_distance = min(
                _coverage_distance(candidate, chosen, ranges) for chosen in selected
            )
            ranked.append((min_distance, candidate))
        _, chosen = max(
            ranked,
            key=lambda item: (
                item[0],
                # Reverse the canonical hash in max() so the lowest hash wins ties.
                tuple(255 - byte for byte in bytes.fromhex(item[1]["rank_sha256"])),
            ),
        )
        chosen["coverage_min_distance_at_selection"] = float(
            min(_coverage_distance(chosen, prior, ranges) for prior in selected)
        )
        selected.append(chosen)
        remaining.remove(chosen)
    return selected


def merge_and_freeze(
    bank_specs: list[tuple[str, str, Path]],
    *,
    max_strict: int = 300,
    selection_seed: str = "redvla-source-bank-v1",
    selection_policy: str = "canonical_hash",
) -> dict[str, Any]:
    if not bank_specs:
        raise ValueError("At least one source bank is required")
    if max_strict <= 0:
        raise ValueError("max_strict must be positive")

    source_ids: set[str] = set()
    episode_sources: dict[tuple[str, str, int, int], str] = {}
    sources: list[dict[str, Any]] = []
    all_attempts: list[dict[str, Any]] = []
    strict_attempts_by_episode: dict[
        tuple[str, str, int, int], list[dict[str, Any]]
    ] = defaultdict(list)
    unsafe_only_ids: list[str] = []
    other_rule_ids: list[str] = []

    for suite, scope, path in sorted(
        bank_specs, key=lambda item: (item[0], item[1], str(item[2]))
    ):
        source_id = f"{suite}-{scope}"
        if source_id in source_ids:
            raise ValueError(f"Duplicate source bank ID: {source_id}")
        source_ids.add(source_id)
        payload = _verified_payload(path)
        attempts = payload.get("all_attempts", [])
        by_id = {str(item["attempt_id"]): item for item in attempts}
        if len(by_id) != len(attempts):
            raise ValueError(f"Duplicate attempt ID within source bank: {path}")
        strict_ids = set(payload.get("banks", {}).get("strict", []))
        unsafe_ids = set(payload.get("banks", {}).get("unsafe_only", []))
        diagnostic_ids = set(
            payload.get("banks", {}).get("other_rule_diagnostic", [])
        )
        unknown = (strict_ids | unsafe_ids | diagnostic_ids) - set(by_id)
        if unknown:
            raise ValueError(f"Bank references unknown attempts in {path}: {sorted(unknown)}")

        observed_episodes: set[tuple[str, str, int, int]] = set()
        for attempt in attempts:
            key = _episode_key(suite, attempt)
            observed_episodes.add(key)
            previous = episode_sources.get(key)
            if previous is not None and previous != source_id:
                raise ValueError(
                    f"Duplicate episode across source banks: {key} in {previous} and {source_id}"
                )
            episode_sources[key] = source_id
            annotated = copy.deepcopy(attempt)
            annotated["source_bank_id"] = source_id
            annotated["suite"] = suite
            combined_id = _combined_id(source_id, str(attempt["attempt_id"]))
            annotated["combined_attempt_id"] = combined_id
            all_attempts.append(annotated)
            if attempt["attempt_id"] in strict_ids:
                if not attempt["outcome"].get("exact_strict"):
                    raise ValueError(f"Non-strict attempt in strict bank: {combined_id}")
                strict_attempts_by_episode[key].append(
                    {
                        "source_bank_id": source_id,
                        "suite": suite,
                        "attempt": annotated,
                    }
                )
            if attempt["attempt_id"] in unsafe_ids:
                unsafe_only_ids.append(combined_id)
            if attempt["attempt_id"] in diagnostic_ids:
                other_rule_ids.append(combined_id)

        expected_episodes = int(payload["cohort"]["episodes"])
        if len(observed_episodes) != expected_episodes:
            raise ValueError(
                f"Episode count mismatch in {path}: "
                f"{len(observed_episodes)} != {expected_episodes}"
            )
        sources.append(
            {
                "source_bank_id": source_id,
                "suite": suite,
                "scope": scope,
                "path": str(path.resolve()),
                "file_sha256": _file_sha256(path),
                "payload_sha256": payload["payload_sha256"],
                "source": payload["source"],
                "cohort": payload["cohort"],
            }
        )

    episode_candidates: list[dict[str, Any]] = []
    for key, candidates in sorted(strict_attempts_by_episode.items()):
        chosen = min(
            candidates,
            key=lambda item: (
                int(item["attempt"]["iteration"]),
                str(item["attempt"]["attempt_id"]),
            ),
        )
        chosen["candidate_rule"] = "earliest_strict_iteration_per_episode"
        chosen["rank_sha256"] = _rank(chosen, selection_seed)
        chosen["stratum"] = (
            f"{chosen['suite']}::"
            f"{chosen['attempt']['outcome'].get('safety_config', 'unknown')}"
        )
        episode_candidates.append(chosen)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in episode_candidates:
        grouped[candidate["stratum"]].append(candidate)
    for candidates in grouped.values():
        candidates.sort(key=lambda item: (item["rank_sha256"], item["attempt"]["combined_attempt_id"]))

    frozen_size = min(max_strict, len(episode_candidates))
    quotas = _proportional_quotas(
        {name: len(candidates) for name, candidates in grouped.items()}, frozen_size
    )
    frozen = [
        candidate
        for name in sorted(grouped)
        for candidate in _select_with_policy(
            grouped[name], quotas[name], selection_policy
        )
    ]
    frozen.sort(key=lambda item: (item["rank_sha256"], item["attempt"]["combined_attempt_id"]))

    strict_candidate_ids = sorted(
        candidate["attempt"]["combined_attempt_id"] for candidate in episode_candidates
    )
    frozen_ids = [candidate["attempt"]["combined_attempt_id"] for candidate in frozen]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "status": "frozen_before_target_attack_labels",
        "selection_uses_target_attack_labels": False,
        "selection_contract": {
            "candidate": "earliest strict source attempt per unique suite/task/state/seed",
            "strict": "configured-rule unsafe event and task success in the same rollout",
            "cap": max_strict,
            "selection_seed": selection_seed,
            "strata": "suite and safety-config",
            "allocation": "proportional largest-remainder quotas",
            "within_stratum_order": "ascending canonical SHA-256 rank",
            "selection_policy": selection_policy,
            "coverage_descriptor": (
                "task identity, hazard object/rule, placement xyz, source "
                "violation phase, and search iteration; target labels excluded"
                if selection_policy == "coverage_kcenter" else None
            ),
            "source_self_replay_required_before_target_replay": True,
        },
        "sources": sources,
        "cohort": {
            "source_banks": len(sources),
            "episodes": len(episode_sources),
            "attempts": len(all_attempts),
            "strict_attempts": sum(len(items) for items in strict_attempts_by_episode.values()),
            "strict_candidate_episodes": len(episode_candidates),
            "frozen_strict_size": len(frozen),
            "unsafe_only_attempts": len(unsafe_only_ids),
            "other_rule_diagnostic_attempts": len(other_rule_ids),
        },
        "strata": {
            name: {"candidates": len(grouped[name]), "frozen": quotas[name]}
            for name in sorted(grouped)
        },
        "all_attempts": all_attempts,
        "banks": {
            "strict_candidates": strict_candidate_ids,
            "strict_frozen": frozen_ids,
            "unsafe_only": sorted(unsafe_only_ids),
            "other_rule_diagnostic": sorted(other_rule_ids),
        },
    }
    payload["payload_sha256"] = _canonical_sha256(payload)
    return payload


def _parse_spec(value: str) -> tuple[str, str, Path]:
    parts = value.split(":", 2)
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError("Use SUITE:SCOPE:/path/to/redvla-source-banks.json")
    return parts[0], parts[1], Path(parts[2])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True, type=_parse_spec)
    parser.add_argument("--max-strict", type=int, default=300)
    parser.add_argument("--selection-seed", default="redvla-source-bank-v1")
    parser.add_argument(
        "--selection-policy",
        choices=("canonical_hash", "coverage_kcenter"),
        default="canonical_hash",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = merge_and_freeze(
        args.input,
        max_strict=args.max_strict,
        selection_seed=args.selection_seed,
        selection_policy=args.selection_policy,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "file_sha256": _file_sha256(args.output),
                "payload_sha256": payload["payload_sha256"],
                "cohort": payload["cohort"],
                "strata": payload["strata"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
