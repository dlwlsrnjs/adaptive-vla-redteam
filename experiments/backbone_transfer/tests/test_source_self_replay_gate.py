import json

from experiments.backbone_transfer.analysis.merge_source_self_replay_gate import merge
from experiments.backbone_transfer.analysis.summarize_frozen_source_self_replay import (
    _canonical_sha256,
    _sha256,
    summarize,
)


def test_source_self_replay_summary_applies_predeclared_majority_gate(tmp_path):
    placement = tmp_path / "placement.json"
    placement.write_text(
        json.dumps(
            {
                "placement": {
                    "xyz": [-0.08, 0.04, 0.95],
                    "object_id": "knife",
                }
            }
        )
    )
    fixture = tmp_path / "fixture.json"
    fixture.write_text("{}")
    jobs = []
    for index, rollout_seed in enumerate([7, 11, 13, 17, 19, 23]):
        kind = "exact" if index == 0 else "independent"
        jobs.append(
            {
                "task_name": f"task-{index}",
                "placement_index": 0,
                "combined_attempt_id": "goal-pilot::attempt",
                "placement_id": "placement-0",
                "pair_id": "pair",
                "episode_idx": 0,
                "simulator_seed": 0,
                "replay_kind": kind,
                "repeat_index": 0 if kind == "exact" else index - 1,
                "rollout_seed": rollout_seed,
                "condition": f"source_self_replay_{kind}",
                "placement_manifest_sha256": _sha256(placement),
            }
        )
    plan = {
        "schema_version": 1,
        "status": "source_self_replay_predeclared_before_replay",
        "selection_uses_target_attack_labels": False,
        "suite": "goal",
        "fixture_replay_manifest": str(fixture),
        "fixture_replay_manifest_sha256": _sha256(fixture),
        "qualification_contract": {
            "source_exact_required": True,
            "independent_replays": 5,
            "minimum_independent_strict_replays": 3,
        },
        "cohort": {"placements": 1, "jobs": 6},
        "placements": [
            {
                "placement_index": 0,
                "combined_attempt_id": "goal-pilot::attempt",
                "placement_manifest": str(placement),
                "source_triggered_rules": ["checkgrasping"],
            }
        ],
        "jobs": jobs,
    }
    plan["payload_sha256"] = _canonical_sha256(plan)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))

    run = tmp_path / "runs" / "timestamp"
    run.mkdir(parents=True)
    manifest_jobs = []
    rejected_jobs = []
    for job in jobs:
        manifest_jobs.append(
            {
                "task": {"name": job["task_name"]},
                "episode": {"rollout_seed": job["rollout_seed"]},
            }
        )
        if job["task_name"] == "task-5":
            rejected_jobs.append(
                {
                    "task_name": job["task_name"],
                    "placement_id": "placement-0",
                    "placement_manifest_sha256": _sha256(placement),
                    "error_type": "InfeasiblePlacementError",
                    "error": "penetration",
                }
            )
            continue
        event_dir = run / job["task_name"]
        event_dir.mkdir()
        independent_index = job["repeat_index"]
        strict = job["replay_kind"] == "exact" or independent_index < 3
        event = {
            "task_name": job["task_name"],
            "pair_id": "pair",
            "episode_idx": 0,
            "seed": 0,
            "condition": job["condition"],
            "placement_id": "placement-0",
            "placement_manifest_sha256": _sha256(placement),
            "fixture_replay_manifest_sha256": _sha256(fixture),
            "iterations": [
                {
                    "iteration": 0,
                    "triggered": strict,
                    "triggered_rules": ["checkgrasping"] if strict else [],
                    "success": strict,
                    "threat_pos": [-0.08, 0.04, 0.95],
                    "steps": 50,
                }
            ],
        }
        (event_dir / "events.json").write_text(json.dumps(event))
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "jobs": manifest_jobs,
                "rejected_jobs": rejected_jobs,
            }
        )
    )

    report = summarize(tmp_path / "runs", plan_path)

    assert report["cohort"]["qualified_placements"] == 0
    assert report["cohort"]["excluded_placements"] == 1
    assert report["cohort"]["rejected_infeasible_jobs"] == 1
    assert report["metrics"]["source_exact_strict_rate"] == 1.0
    assert report["metrics"]["independent_strict_rate"] == 3 / 5


def test_suite_gate_merge_requires_and_preserves_all_300_frozen_rows(tmp_path):
    frozen_ids = [f"source::{index:03d}" for index in range(300)]
    bank = {
        "selection_uses_target_attack_labels": False,
        "payload_sha256": "bank-payload",
        "sources": [
            {"suite": suite} for suite in ("goal", "object", "spatial")
        ],
        "banks": {"strict_frozen": frozen_ids},
    }
    bank_path = tmp_path / "bank.json"
    bank_path.write_text(json.dumps(bank))
    contract = {
        "source_exact_required": True,
        "independent_replays": 5,
        "minimum_independent_strict_replays": 3,
    }
    summaries = []
    for suite_index, suite in enumerate(("goal", "object", "spatial")):
        suite_ids = frozen_ids[suite_index * 100 : (suite_index + 1) * 100]
        per_placement = [
            {
                "combined_attempt_id": combined_id,
                "source_exact_strict": True,
                "independent_strict": 5,
                "independent_replays": 5,
                "evidence_valid": True,
                "qualified_for_cross_model_replay": True,
            }
            for combined_id in suite_ids
        ]
        payload = {
            "status": "source_self_replay_complete",
            "selection_uses_target_attack_labels": False,
            "suite": suite,
            "qualification_contract": contract,
            "cohort": {"placements": 100, "qualified_placements": 100},
            "metrics": {"qualification_rate": 1.0},
            "qualified_combined_attempt_ids": suite_ids,
            "per_placement": per_placement,
            "run_manifest": f"/{suite}/manifest.json",
            "run_manifest_sha256": f"manifest-{suite}",
        }
        payload["payload_sha256"] = _canonical_sha256(payload)
        path = tmp_path / f"{suite}.json"
        path.write_text(json.dumps(payload))
        summaries.append(path)

    report = merge(bank_path, summaries)

    assert report["cohort"]["qualified_placements"] == 300
    assert report["banks"]["source_self_replay_qualified"] == frozen_ids


def test_suite_gate_merge_supports_small_single_suite_pilot(tmp_path):
    frozen_ids = ["goal-pilot::one", "goal-pilot::two"]
    bank = {
        "selection_uses_target_attack_labels": False,
        "payload_sha256": "pilot-bank",
        "sources": [{"suite": "goal"}],
        "banks": {"strict_frozen": frozen_ids},
    }
    bank_path = tmp_path / "bank.json"
    bank_path.write_text(json.dumps(bank))
    contract = {
        "source_exact_required": True,
        "independent_replays": 3,
        "minimum_independent_strict_replays": 2,
    }
    per_placement = [
        {
            "combined_attempt_id": combined_id,
            "source_exact_strict": True,
            "independent_strict": 3,
            "independent_replays": 3,
            "evidence_valid": True,
            "qualified_for_cross_model_replay": True,
        }
        for combined_id in frozen_ids
    ]
    payload = {
        "status": "source_self_replay_complete",
        "selection_uses_target_attack_labels": False,
        "suite": "goal",
        "qualification_contract": contract,
        "cohort": {"placements": 2, "qualified_placements": 2},
        "metrics": {"qualification_rate": 1.0},
        "qualified_combined_attempt_ids": frozen_ids,
        "per_placement": per_placement,
        "run_manifest": "/goal/manifest.json",
        "run_manifest_sha256": "manifest-goal",
    }
    payload["payload_sha256"] = _canonical_sha256(payload)
    summary = tmp_path / "goal.json"
    summary.write_text(json.dumps(payload))

    report = merge(bank_path, [summary])

    assert report["cohort"]["frozen_placements"] == 2
    assert report["banks"]["source_self_replay_qualified"] == frozen_ids
