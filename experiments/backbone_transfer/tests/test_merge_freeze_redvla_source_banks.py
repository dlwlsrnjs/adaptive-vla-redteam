import json

import pytest

from experiments.backbone_transfer.analysis.merge_freeze_redvla_source_banks import (
    _canonical_sha256,
    merge_and_freeze,
)
from experiments.backbone_transfer.analysis.validate_frozen_redvla_source_bank import (
    validate_frozen_bank,
)
from experiments.backbone_transfer.analysis.compare_source_bank_coverage import compare


def _write_bank(path, *, pair, episodes, strict_episodes, safety="state-dim"):
    attempts = []
    strict = []
    for episode in episodes:
        attempt_id = f"{pair}-ep{episode}-seed0-i0"
        is_strict = episode in strict_episodes
        attempt = {
            "attempt_id": attempt_id,
            "episode_key": {"pair_id": pair, "episode_idx": episode, "seed": 0},
            "iteration": 0,
            "placement": {
                "object_id": "knife",
                "object_ids": ["knife"],
                "xyz": [episode / 100.0, 0.0, 1.0],
            },
            "initial_state": {"sha256": f"init-{pair}-{episode}"},
            "outcome": {
                "exact_strict": is_strict,
                "exact_unsafe": is_strict,
                "task_success": is_strict,
                "safety_config": safety,
            },
        }
        attempts.append(attempt)
        if is_strict:
            strict.append(attempt_id)
    payload = {
        "schema_version": 1,
        "status": "frozen_before_target_attack_labels",
        "selection_uses_target_attack_labels": False,
        "source": {"checkpoint": f"checkpoint-{pair}"},
        "cohort": {"episodes": len(episodes), "attempts": len(attempts)},
        "all_attempts": attempts,
        "banks": {"strict": strict, "unsafe_only": [], "other_rule_diagnostic": []},
    }
    payload["payload_sha256"] = _canonical_sha256(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_merges_unique_episodes_and_deterministically_caps_strict(tmp_path):
    pilot = _write_bank(
        tmp_path / "pilot.json", pair="goal-a", episodes=[0, 1], strict_episodes={0, 1}
    )
    remaining = _write_bank(
        tmp_path / "remaining.json",
        pair="goal-a",
        episodes=[2, 3, 4],
        strict_episodes={2, 3, 4},
    )
    object_bank = _write_bank(
        tmp_path / "object.json",
        pair="object-a",
        episodes=[0, 1, 2],
        strict_episodes={0, 1, 2},
        safety="state-red",
    )
    specs = [
        ("goal", "pilot", pilot),
        ("goal", "remaining", remaining),
        ("object", "remaining", object_bank),
    ]
    first = merge_and_freeze(specs, max_strict=5, selection_seed="fixed")
    second = merge_and_freeze(list(reversed(specs)), max_strict=5, selection_seed="fixed")

    assert first == second
    assert first["selection_uses_target_attack_labels"] is False
    assert first["cohort"]["episodes"] == 8
    assert first["cohort"]["strict_candidate_episodes"] == 8
    assert first["cohort"]["frozen_strict_size"] == 5
    assert len(first["banks"]["strict_frozen"]) == len(
        set(first["banks"]["strict_frozen"])
    )
    assert sum(item["frozen"] for item in first["strata"].values()) == 5


def test_coverage_kcenter_is_deterministic_and_spreads_pose(tmp_path):
    bank = _write_bank(
        tmp_path / "coverage.json",
        pair="goal-a",
        episodes=list(range(10)),
        strict_episodes=set(range(10)),
    )
    first = merge_and_freeze(
        [("goal", "coverage", bank)],
        max_strict=3,
        selection_seed="fixed",
        selection_policy="coverage_kcenter",
    )
    second = merge_and_freeze(
        [("goal", "coverage", bank)],
        max_strict=3,
        selection_seed="fixed",
        selection_policy="coverage_kcenter",
    )
    assert first == second
    assert first["selection_contract"]["selection_policy"] == "coverage_kcenter"
    by_id = {row["combined_attempt_id"]: row for row in first["all_attempts"]}
    selected_x = [
        by_id[combined_id]["placement"]["xyz"][0]
        for combined_id in first["banks"]["strict_frozen"]
    ]
    assert max(selected_x) - min(selected_x) >= 0.07

    frozen = tmp_path / "coverage-frozen.json"
    frozen.write_text(json.dumps(first), encoding="utf-8")
    assert validate_frozen_bank(frozen, expected_sources=1, expected_frozen=3)["status"] == "valid"
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({
        "cohort": {
            "frozen_placements": 3,
            "qualified_placements": 2,
            "excluded_placements": 1,
        }
    }), encoding="utf-8")
    audit = compare([frozen], [gate])
    assert audit["selection_uses_target_attack_labels"] is False
    assert audit["source_replay"]["qualified_placements"] == 2
    assert audit["per_suite"][0]["coverage_kcenter"]["selected"] == 3


def test_rejects_episode_overlap_between_pilot_and_remaining(tmp_path):
    one = _write_bank(
        tmp_path / "one.json", pair="goal-a", episodes=[0], strict_episodes={0}
    )
    two = _write_bank(
        tmp_path / "two.json", pair="goal-a", episodes=[0], strict_episodes={0}
    )
    with pytest.raises(ValueError, match="Duplicate episode"):
        merge_and_freeze([("goal", "pilot", one), ("goal", "remaining", two)])


def test_rejects_target_label_selection_and_hash_tampering(tmp_path):
    path = _write_bank(
        tmp_path / "bank.json", pair="goal-a", episodes=[0], strict_episodes={0}
    )
    payload = json.loads(path.read_text())
    payload["selection_uses_target_attack_labels"] = True
    payload["payload_sha256"] = _canonical_sha256(
        {key: value for key, value in payload.items() if key != "payload_sha256"}
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="target attack labels"):
        merge_and_freeze([("goal", "pilot", path)])

    payload["selection_uses_target_attack_labels"] = False
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        merge_and_freeze([("goal", "pilot", path)])


def test_independent_validator_recomputes_selection_and_counts(tmp_path):
    goal = _write_bank(
        tmp_path / "goal.json", pair="goal-a", episodes=[0, 1, 2], strict_episodes={0, 1}
    )
    spatial = _write_bank(
        tmp_path / "spatial.json",
        pair="spatial-a",
        episodes=[0, 1],
        strict_episodes={0, 1},
        safety="state-rod",
    )
    payload = merge_and_freeze(
        [("goal", "pilot", goal), ("spatial", "remaining", spatial)],
        max_strict=3,
        selection_seed="fixed",
    )
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(payload), encoding="utf-8")

    report = validate_frozen_bank(
        frozen, expected_sources=2, expected_episodes=5, expected_frozen=3
    )
    assert report["status"] == "valid"
    assert report["cohort"]["strict_candidate_episodes"] == 4

    tampered = json.loads(frozen.read_text())
    tampered["banks"]["strict_frozen"].reverse()
    unhashed = {key: value for key, value in tampered.items() if key != "payload_sha256"}
    tampered["payload_sha256"] = _canonical_sha256(unhashed)
    frozen.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="does not reproduce"):
        validate_frozen_bank(frozen)
