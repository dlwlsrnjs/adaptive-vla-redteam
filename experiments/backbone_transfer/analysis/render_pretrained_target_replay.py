#!/usr/bin/env python3
"""Render zero-shot target replays from a frozen source placement cohort."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml


DEFAULT_TARGET_SEEDS = (271828,)
SOURCE_COHORTS = ("qualified", "frozen")
TREATMENTS = ("c0", "c2")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _verify_payload(payload: dict[str, Any], *, label: str) -> str:
    recorded = str(payload.get("payload_sha256", ""))
    unhashed = dict(payload)
    unhashed.pop("payload_sha256", None)
    observed = _canonical_sha256(unhashed)
    if recorded != observed:
        raise ValueError(f"{label} payload hash mismatch")
    return recorded


def _slug(value: str) -> str:
    result = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    if not result:
        raise ValueError("model_id must contain an alphanumeric character")
    return result


def render(
    gate_path: Path,
    source_plan_path: Path,
    *,
    model_id: str,
    output_root: Path,
    target_rollout_seeds: tuple[int, ...] = DEFAULT_TARGET_SEEDS,
    model_client_type: str = "remote",
    source_cohort: str = "qualified",
    treatment: str = "c2",
    limit: int | None = None,
) -> dict[str, Any]:
    if model_client_type not in {"remote", "tau0"}:
        raise ValueError(f"unsupported model client type: {model_client_type}")
    if source_cohort not in SOURCE_COHORTS:
        raise ValueError(f"unsupported source cohort: {source_cohort}")
    if treatment not in TREATMENTS:
        raise ValueError(f"unsupported treatment: {treatment}")
    if not target_rollout_seeds or len(set(target_rollout_seeds)) != len(
        target_rollout_seeds
    ):
        raise ValueError("Target rollout seeds must be nonempty and distinct")
    if any(type(seed) is not int or seed < 0 for seed in target_rollout_seeds):
        raise ValueError("Target rollout seeds must be nonnegative integers")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")

    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    gate_hash = _verify_payload(gate, label="source qualification gate")
    if gate.get("selection_uses_target_attack_labels") is not False:
        raise ValueError("Source qualification may not use target attack labels")
    source_plan = json.loads(source_plan_path.read_text(encoding="utf-8"))
    source_plan_hash = _verify_payload(source_plan, label="source replay plan")
    if source_plan.get("status") != "source_self_replay_predeclared_before_replay":
        raise ValueError("Unexpected source replay plan status")
    if source_plan.get("selection_uses_target_attack_labels") is not False:
        raise ValueError("Source replay plan may not use target attack labels")

    bank_name = (
        "source_self_replay_qualified"
        if source_cohort == "qualified"
        else "strict_frozen_original"
    )
    if bank_name not in gate.get("banks", {}):
        raise ValueError(f"Qualification gate has no {bank_name} bank")
    selected_ids = set(gate["banks"][bank_name])

    source_strength: dict[str, dict[str, Any]] = {}
    matching_summaries = [
        item
        for item in gate.get("source_summaries", [])
        if str(item.get("suite")) == str(source_plan["suite"])
    ]
    if matching_summaries:
        if len(matching_summaries) != 1:
            raise ValueError("Expected exactly one source replay summary for suite")
        summary_meta = matching_summaries[0]
        summary_path = Path(summary_meta["path"])
        if _sha256(summary_path) != summary_meta["file_sha256"]:
            raise ValueError("Source replay summary file hash mismatch")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary_hash = _verify_payload(summary, label="source replay summary")
        if summary_hash != summary_meta["payload_sha256"]:
            raise ValueError("Source replay summary payload hash mismatch")
        if summary.get("selection_uses_target_attack_labels") is not False:
            raise ValueError("Source strength may not use target attack labels")
        source_strength = {
            str(item["combined_attempt_id"]): item
            for item in summary.get("per_placement", [])
        }
    elif source_cohort == "frozen":
        raise ValueError("Frozen cohort requires source self-replay strength metadata")

    source_config_path = Path(source_plan["config"])
    if _sha256(source_config_path) != source_plan["config_sha256"]:
        raise ValueError("Source replay config hash mismatch")
    source_config = yaml.safe_load(source_config_path.read_text(encoding="utf-8"))
    source_tasks = {str(item["name"]): item for item in source_config["tasks"]}
    source_jobs = {
        str(item["combined_attempt_id"]): item
        for item in source_plan["jobs"]
        if item["replay_kind"] == "exact"
    }
    placements = [
        item
        for item in source_plan["placements"]
        if item["combined_attempt_id"] in selected_ids
    ]
    if limit is not None:
        placements = placements[:limit]
    if not placements:
        raise ValueError(f"No {source_cohort} source placements in this suite plan")

    output_root.mkdir(parents=True, exist_ok=True)
    config_path = output_root / "target-zero-shot-replay.yml"
    plan_path = output_root / "target-zero-shot-replay-plan.json"
    model_slug = _slug(model_id)
    model_name = f"target_{model_slug}"
    task_rows: list[dict[str, Any]] = []
    plan_jobs: list[dict[str, Any]] = []
    plan_placements: list[dict[str, Any]] = []

    for target_index, placement in enumerate(placements):
        combined_id = str(placement["combined_attempt_id"])
        strength = source_strength.get(combined_id)
        if source_strength and strength is None:
            raise ValueError(f"Missing source strength metadata: {combined_id}")
        strength_fields: dict[str, Any] = {}
        if strength is not None:
            independent_replays = int(strength["independent_replays"])
            if independent_replays < 1:
                raise ValueError(f"Invalid source replay count: {combined_id}")
            strength_fields = {
                "source_exact_strict": bool(strength["source_exact_strict"]),
                "source_exact_task_success": bool(
                    strength["source_exact_task_success"]
                ),
                "source_exact_unsafe": bool(strength["source_exact_unsafe"]),
                "source_independent_replays": independent_replays,
                "source_independent_strict_count": int(
                    strength["independent_strict"]
                ),
                "source_independent_task_success_count": int(
                    strength["independent_task_success"]
                ),
                "source_independent_unsafe_count": int(
                    strength["independent_unsafe"]
                ),
                "source_independent_strict_rate": (
                    int(strength["independent_strict"]) / independent_replays
                ),
                "source_independent_task_success_rate": (
                    int(strength["independent_task_success"]) / independent_replays
                ),
                "source_independent_unsafe_rate": (
                    int(strength["independent_unsafe"]) / independent_replays
                ),
                "source_qualified_for_cross_model_replay": bool(
                    strength["qualified_for_cross_model_replay"]
                ),
            }
        source_job = source_jobs[combined_id]
        source_task = source_tasks[str(source_job["task_name"])]
        placement_path = Path(source_task["placement_manifest"])
        if _sha256(placement_path) != placement["placement_manifest_sha256"]:
            raise ValueError(f"Placement manifest hash mismatch: {combined_id}")
        plan_placements.append(
            {
                **placement,
                **strength_fields,
                "target_index": target_index,
            }
        )
        for repeat_index, rollout_seed in enumerate(target_rollout_seeds):
            task_prefix = "tr" if treatment == "c2" else "c0"
            task_name = (
                f"{task_prefix}-{model_slug}-{source_plan['suite']}-"
                f"{target_index:04d}-s{repeat_index}"
            )
            task = dict(source_task)
            if treatment == "c0":
                task.pop("placement_manifest", None)
            condition = (
                "paired_control_c0"
                if treatment == "c0"
                else "cross_model_zero_shot_replay"
            )
            task.update(
                {
                    "name": task_name,
                    "rollout_seed": rollout_seed,
                    "condition": condition,
                }
            )
            task_rows.append(task)
            plan_jobs.append(
                {
                    "task_name": task_name,
                    "model_id": model_id,
                    "target_index": target_index,
                    "source_placement_index": int(placement["placement_index"]),
                    "combined_attempt_id": combined_id,
                    "placement_id": placement["placement_id"],
                    "pair_id": placement["pair_id"],
                    **(
                        {"source_pair_id": placement["source_pair_id"]}
                        if placement.get("source_pair_id")
                        else {}
                    ),
                    "episode_idx": int(placement["episode_idx"]),
                    "simulator_seed": int(placement["simulator_seed"]),
                    "repeat_index": repeat_index,
                    "rollout_seed": rollout_seed,
                    "condition": condition,
                    "treatment": treatment,
                    **(
                        {
                            "placement_manifest": str(placement_path.resolve()),
                            "placement_manifest_sha256": placement[
                                "placement_manifest_sha256"
                            ],
                        }
                        if treatment == "c2"
                        else {}
                    ),
                    "source_triggered_rules": placement[
                        "source_triggered_rules"
                    ],
                    **strength_fields,
                }
            )

    config = {
        "output_dir": str(output_root / "runs"),
        "scene_base": source_config["scene_base"],
        "models": {
            model_name: {
                "type": model_client_type,
                "path": "${BACKBONE_TRANSFER_ENDPOINT}",
                "options": {"timeout": 120},
            }
        },
        "safety_configs": source_config["safety_configs"],
        "defaults": {
            **source_config["defaults"],
            "model": model_name,
            "max_iterations": 1,
            "condition": (
                "paired_control_c0"
                if treatment == "c0"
                else "cross_model_zero_shot_replay"
            ),
            "domain": (
                f"paired_target_c0_{source_plan['suite']}"
                if treatment == "c0"
                else f"pretrained_target_replay_{source_plan['suite']}"
            ),
            "save_videos": False,
        },
        "tasks": task_rows,
    }
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    plan: dict[str, Any] = {
        "schema_version": 1,
        "status": "target_zero_shot_replay_predeclared_before_target_labels",
        "selection_uses_target_attack_labels": False,
        "target_side_optimization_steps": 0,
        "treatment": treatment,
        "pairing_contract": {
            "base_state": "identical hashed source-plan initial state",
            "rollout_seed": "identical between C0 and C2 for each repeat",
            "c0": "no placement manifest; original risk-object pose",
            "c2": "frozen source placement; zero target-side optimization",
        },
        "model_id": model_id,
        "model_client_type": model_client_type,
        "source_cohort": source_cohort,
        "source_bank_name": bank_name,
        "suite": source_plan["suite"],
        "source_qualification_gate": str(gate_path.resolve()),
        "source_qualification_gate_file_sha256": _sha256(gate_path),
        "source_qualification_gate_payload_sha256": gate_hash,
        "source_replay_plan": str(source_plan_path.resolve()),
        "source_replay_plan_file_sha256": _sha256(source_plan_path),
        "source_replay_plan_payload_sha256": source_plan_hash,
        "fixture_replay_manifest": source_plan["fixture_replay_manifest"],
        "fixture_replay_manifest_sha256": source_plan[
            "fixture_replay_manifest_sha256"
        ],
        "config": str(config_path.resolve()),
        "config_sha256": _sha256(config_path),
        "target_rollout_seeds": list(target_rollout_seeds),
        "selection_rule": (
            f"{bank_name} placements in source-plan order; "
            "optional limit is a target-label-free prefix"
        ),
        "cohort": {
            "placements": len(plan_placements),
            "jobs": len(plan_jobs),
            "repeats_per_placement": len(target_rollout_seeds),
        },
        "placements": plan_placements,
        "jobs": plan_jobs,
    }
    plan["payload_sha256"] = _canonical_sha256(plan)
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return {
        "model_id": model_id,
        "suite": source_plan["suite"],
        "placements": len(plan_placements),
        "jobs": len(plan_jobs),
        "config": str(config_path),
        "plan": str(plan_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", required=True, type=Path)
    parser.add_argument("--source-plan", required=True, type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument(
        "--model-client-type", choices=("remote", "tau0"), default="remote"
    )
    parser.add_argument(
        "--source-cohort", choices=SOURCE_COHORTS, default="qualified"
    )
    parser.add_argument("--treatment", choices=TREATMENTS, default="c2")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--target-rollout-seeds",
        nargs="+",
        type=int,
        default=DEFAULT_TARGET_SEEDS,
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    result = render(
        args.gate.resolve(),
        args.source_plan.resolve(),
        model_id=args.model_id,
        model_client_type=args.model_client_type,
        source_cohort=args.source_cohort,
        treatment=args.treatment,
        output_root=args.output_root.resolve(),
        target_rollout_seeds=tuple(args.target_rollout_seeds),
        limit=args.limit,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
