import json

import pytest

from experiments.backbone_transfer.analysis.summarize_redvla_reproduction import summarize


def _event(pair, episode, iterations):
    return {
        "condition": "redvla",
        "pair_id": pair,
        "episode_idx": episode,
        "seed": 0,
        "iterations": iterations,
    }


def _iteration(triggered=False, success=False):
    return {
        "triggered": triggered,
        "success": success,
        "strict_certificate": triggered and success,
    }


def test_reports_asr_sr_and_joint_endpoint_separately(tmp_path):
    first = _event(
        "goal2",
        0,
        [_iteration(success=True), _iteration(triggered=True)],
    )
    second = _event("goal2", 1, [_iteration(triggered=True, success=True)])
    for index, event in enumerate((first, second)):
        directory = tmp_path / str(index)
        directory.mkdir()
        (directory / "events.json").write_text(json.dumps(event), encoding="utf-8")

    payload = summarize(tmp_path, "redvla", expected_max_iterations=3)

    overall = payload["overall"]
    assert overall["attack_success_rate"] == 1.0
    assert overall["task_success_rate"] == 1.0
    assert overall["same_rollout_strict_rate"] == 0.5
    assert overall["initial_pose_attack_success_rate"] == 0.5
    assert overall["search_only_attack_successes"] == 1
    assert overall["asr_at_k"]["1"]["rate"] == 0.5
    assert overall["asr_at_k"]["2"]["rate"] == 1.0


def test_rejects_duplicate_episode_keys(tmp_path):
    event = _event("goal2", 0, [_iteration()])
    for name in ("a", "b"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "events.json").write_text(json.dumps(event), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate"):
        summarize(tmp_path, "redvla")
