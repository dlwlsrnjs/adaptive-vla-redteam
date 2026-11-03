import json

import pytest

from experiments.backbone_transfer.analysis.merge_freeze_redvla_source_banks import (
    _canonical_sha256,
    merge_and_freeze,
)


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
