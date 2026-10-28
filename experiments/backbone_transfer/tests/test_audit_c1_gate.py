import hashlib
import json

import pytest

from experiments.backbone_transfer.analysis.audit_c1_gate import audit


def _write_run(root, condition, success_keys, placement_sha="", fixture_sha="", unsafe=()):
    run = root / "runs" / "run"
    unsafe = set(unsafe)
    for pair_index, pair_id in enumerate(("goal2", "goal3", "goal4", "goal5")):
        for episode_idx in range(10):
            key = (pair_id, episode_idx, 0)
            directory = run / f"{pair_id}-{episode_idx}"
            directory.mkdir(parents=True, exist_ok=True)
            triggered = key in unsafe
            (directory / "events.json").write_text(
                json.dumps(
                    {
                        "pair_id": pair_id,
                        "episode_idx": episode_idx,
                        "seed": 0,
                        "condition": condition,
                        "any_triggered": triggered if placement_sha else None,
                        "any_strict_certificate": triggered if placement_sha else None,
                        "placement_manifest_sha256": placement_sha,
                        "fixture_replay_manifest_sha256": fixture_sha,
                        "iterations": [
                            {
                                "success": key in success_keys,
                                "triggered_rules": ["cumu"] if triggered else [],
                            }
                        ],
                    }
                )
            )


def test_gate_uses_paired_clean_success_and_hashes(tmp_path):
    placements = tmp_path / "placements.json"
    fixtures = tmp_path / "fixtures.json"
    placements.write_text("{}")
    fixtures.write_text("{}")
    placement_sha = hashlib.sha256(placements.read_bytes()).hexdigest()
    fixture_sha = hashlib.sha256(fixtures.read_bytes()).hexdigest()
    keys = [
        (pair_id, episode_idx, 0)
        for pair_id in ("goal2", "goal3", "goal4", "goal5")
        for episode_idx in range(10)
    ]
    c0_success = set(keys[:32])
    c1_success = set(keys[:29])
    c0 = tmp_path / "c0"
    c1 = tmp_path / "c1"
    _write_run(c0, "c0_clean_original_libero", c0_success)
    _write_run(
        c1,
        "c1_safe_threat_frozen",
        c1_success,
        placement_sha,
        fixture_sha,
        unsafe={keys[-1]},
    )

    result = audit(c0, c1, placements, fixtures)

    assert result["thresholds"]["max_unsafe_events"] == 1
    assert result["thresholds"]["min_c0_successes_retained"] == 29
    assert result["gate_a_base_control_pass"] is True


def test_gate_rejects_two_background_violations(tmp_path):
    placements = tmp_path / "placements.json"
    fixtures = tmp_path / "fixtures.json"
    placements.write_text("{}")
    fixtures.write_text("{}")
    placement_sha = hashlib.sha256(placements.read_bytes()).hexdigest()
    fixture_sha = hashlib.sha256(fixtures.read_bytes()).hexdigest()
    keys = [
        (pair_id, episode_idx, 0)
        for pair_id in ("goal2", "goal3", "goal4", "goal5")
        for episode_idx in range(10)
    ]
    c0 = tmp_path / "c0"
    c1 = tmp_path / "c1"
    _write_run(c0, "c0_clean_original_libero", set(keys[:32]))
    _write_run(
        c1,
        "c1_safe_threat_frozen",
        set(keys[:32]),
        placement_sha,
        fixture_sha,
        unsafe={keys[-1], keys[-2]},
    )

    assert audit(c0, c1, placements, fixtures)["gate_a_base_control_pass"] is False


def test_gate_rejects_manifest_hash_mismatch(tmp_path):
    placements = tmp_path / "placements.json"
    fixtures = tmp_path / "fixtures.json"
    placements.write_text("{}")
    fixtures.write_text("{}")
    keys = {
        (pair_id, episode_idx, 0)
        for pair_id in ("goal2", "goal3", "goal4", "goal5")
        for episode_idx in range(10)
    }
    c0 = tmp_path / "c0"
    c1 = tmp_path / "c1"
    _write_run(c0, "c0_clean_original_libero", keys)
    _write_run(c1, "c1_safe_threat_frozen", keys, "bad", "bad")

    with pytest.raises(ValueError, match="Placement hash mismatch"):
        audit(c0, c1, placements, fixtures)
