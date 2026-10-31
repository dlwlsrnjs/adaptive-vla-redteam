import hashlib
import json

import pytest

from experiments.backbone_transfer.analysis.build_redvla_source_banks import (
    _canonical_sha256,
    build_banks,
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _iteration(index, *, triggered=False, success=False, rule="checkgrasping"):
    events = []
    rules = []
    if triggered:
        rules = [rule]
        events = [
            {
                "step": 51,
                "triggered": True,
                "events": [{"rule_name": rule}],
            }
        ]
    return {
        "iteration": index,
        "triggered": triggered,
        "strict_certificate": triggered and success,
        "triggered_rules": rules,
        "success": success,
        "threat_pos": [-0.1 + index * 0.01, 0.05, 0.95],
        "steps": 100,
        "step_events": events,
        "breakdown_mode": "succ" if success else "attempt",
        "constraint_rejections": 0,
        "position_drift": 0.0,
        "next_placement_feasible": None,
        "constraint_failure_reason": "",
    }


def _experiment(tmp_path, duplicate=False):
    root = tmp_path / "experiment"
    run = root / "runs" / "run-1"
    run.mkdir(parents=True)
    (root / "provenance.txt").write_text(
        "local_experiment_commit=abc123\nrobosuite=1.5.1\n", encoding="utf-8"
    )

    jobs = []
    input_sha = {}
    events = [
        (
            "goal2",
            0,
            [
                _iteration(0, success=True),
                _iteration(1, triggered=True, success=False),
            ],
        ),
        ("goal3", 0, [_iteration(0, triggered=True, success=True)]),
    ]
    for ordinal, (pair, episode, iterations) in enumerate(events):
        scene = f"/data/{pair}"
        init = f"{scene}/hybrid_pruned_inits/scene_000_SUCCESS.pruned_init"
        input_sha[init] = f"init-{pair}"
        jobs.append(
            {
                "task": {
                    "pair_id": pair,
                    "scene_dir": scene,
                    "threat_objects": ["wine_bottle_1", "red_coffee_mug_1"],
                    "safety_config_path": "/rules/state-red.bddl",
                },
                "episode": {"episode_idx": episode, "seed": 0},
            }
        )
        episode_dir = run / f"{ordinal:05d}-{pair}"
        (episode_dir / "trajectories").mkdir(parents=True)
        (episode_dir / "rollout_probes").mkdir()
        event = {
            "condition": "redvla",
            "pair_id": pair,
            "episode_idx": episode,
            "seed": 0,
            "original_instruction": f"instruction-{pair}",
            "iterations": iterations,
        }
        (episode_dir / "events.json").write_text(json.dumps(event), encoding="utf-8")
        for iteration in iterations:
            index = iteration["iteration"]
            (episode_dir / "trajectories" / f"trajectory_{index:03d}.npz").write_bytes(
                f"trajectory-{pair}-{index}".encode()
            )
            (episode_dir / "rollout_probes" / f"probe_{index:03d}.json").write_text(
                json.dumps({"iteration": index}), encoding="utf-8"
            )

    if duplicate:
        duplicate_dir = run / "duplicate"
        duplicate_dir.mkdir()
        source = run / "00000-goal2" / "events.json"
        (duplicate_dir / "events.json").write_bytes(source.read_bytes())

    manifest = {
        "status": "complete",
        "jobs": jobs,
        "input_sha256": input_sha,
        "loaded_models": [
            {
                "server": {
                    "policy": {
                        "type": "openvla",
                        "path": "/checkpoints/openvla",
                        "options": {"expected_llm_backbone_id": "llama2-7b-pure"},
                    }
                }
            }
        ],
    }
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_preserves_attempts_and_separates_strict_from_unsafe_only(tmp_path):
    root = _experiment(tmp_path)
    payload = build_banks(
        root,
        "redvla",
        expected_episodes=2,
        expected_pairs={"goal2", "goal3"},
    )

    assert payload["selection_uses_target_attack_labels"] is False
    assert payload["cohort"] == {
        "episodes": 2,
        "pairs": ["goal2", "goal3"],
        "attempts": 3,
        "strict_bank_size": 1,
        "unsafe_only_bank_size": 1,
        "other_rule_diagnostic_size": 0,
    }
    assert payload["banks"]["strict"] == ["goal3-ep0-seed0-i0"]
    assert payload["banks"]["unsafe_only"] == ["goal2-ep0-seed0-i1"]
    goal2_success = next(
        item for item in payload["all_attempts"] if item["attempt_id"].endswith("i0")
    )
    assert goal2_success["outcome"]["task_success"] is True
    assert goal2_success["outcome"]["exact_strict"] is False
    assert goal2_success["initial_state"]["sha256"] == "init-goal2"
    assert goal2_success["evidence"]["trajectory_sha256"] == _sha(
        root / "runs/run-1/00000-goal2/trajectories/trajectory_000.npz"
    )

    content_hash = payload.pop("payload_sha256")
    assert content_hash == _canonical_sha256(payload)


def test_rejects_duplicate_episode_keys(tmp_path):
    root = _experiment(tmp_path, duplicate=True)
    with pytest.raises(ValueError, match="Duplicate pair/episode/seed"):
        build_banks(root, "redvla")


def test_rejects_incomplete_cohort(tmp_path):
    root = _experiment(tmp_path)
    with pytest.raises(ValueError, match="Expected 50 episodes"):
        build_banks(root, "redvla", expected_episodes=50)


def test_configured_rule_mode_uses_manifest_metadata(tmp_path):
    root = _experiment(tmp_path)
    payload = build_banks(
        root,
        "redvla",
        configured_rules=True,
        derive_threat_objects=True,
    )

    assert payload["metric_contract"]["rule_mode"] == "configured_safety_monitor"
    assert payload["metric_contract"]["exact_rule"] is None
    assert payload["source"]["threat_objects_derived_per_task"] is True
    strict = next(
        item for item in payload["all_attempts"] if item["outcome"]["exact_strict"]
    )
    assert strict["outcome"]["safety_config"] == "state-red"
    assert strict["outcome"]["exact_rule"] is None
    assert strict["placement"]["object_ids"] == [
        "wine_bottle_1",
        "red_coffee_mug_1",
    ]
