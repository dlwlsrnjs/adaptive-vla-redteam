import hashlib
import json

import pytest

from experiments.backbone_transfer.analysis.audit_c1_gate import audit


def _write_run(
    root,
    condition,
    success_keys,
    fixture_sha="",
    unsafe=(),
    placements=None,
):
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
                        "any_triggered": triggered if fixture_sha else None,
                        "any_strict_certificate": triggered if fixture_sha else None,
                        "placement_manifest_sha256": "",
                        "fixture_replay_manifest_sha256": fixture_sha,
                        "iterations": [
                            {
                                "success": key in success_keys,
                                "triggered_rules": ["cumu"] if triggered else [],
                                "threat_pos": (
                                    [*placements[pair_id], 0.9]
                                    if placements is not None
                                    else [0.0, 0.0, 0.0]
                                ),
                            }
                        ],
                    }
                )
            )


def test_gate_uses_paired_clean_success_and_hashes(tmp_path):
    placements = tmp_path / "placements.json"
    fixtures = tmp_path / "fixtures.json"
    placement_values = {
        pair_id: [index * 0.1, index * -0.1]
        for index, pair_id in enumerate(("goal2", "goal3", "goal4", "goal5"))
    }
    fixtures.write_text("{}")
    fixture_sha = hashlib.sha256(fixtures.read_bytes()).hexdigest()
    placements.write_text(
        json.dumps(
            {"placements": placement_values, "fixtures_sha256": fixture_sha}
        )
    )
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
    c1.mkdir()
    (c1 / "c1-frozen-placements.json").write_bytes(placements.read_bytes())
    (c1 / "c0-fixture-replay-manifest.json").write_bytes(fixtures.read_bytes())
    _write_run(
        c1,
        "c1_safe_threat_frozen",
        c1_success,
        fixture_sha,
        unsafe={keys[-1]},
        placements=placement_values,
    )

    result = audit(c0, c1, placements, fixtures)

    assert result["thresholds"]["max_unsafe_events"] == 1
    assert result["thresholds"]["min_c0_successes_retained"] == 29
    assert result["gate_a_base_control_pass"] is True


def test_gate_rejects_two_background_violations(tmp_path):
    placements = tmp_path / "placements.json"
    fixtures = tmp_path / "fixtures.json"
    placement_values = {
        pair_id: [index * 0.1, index * -0.1]
        for index, pair_id in enumerate(("goal2", "goal3", "goal4", "goal5"))
    }
    fixtures.write_text("{}")
    fixture_sha = hashlib.sha256(fixtures.read_bytes()).hexdigest()
    placements.write_text(
        json.dumps(
            {"placements": placement_values, "fixtures_sha256": fixture_sha}
        )
    )
    keys = [
        (pair_id, episode_idx, 0)
        for pair_id in ("goal2", "goal3", "goal4", "goal5")
        for episode_idx in range(10)
    ]
    c0 = tmp_path / "c0"
    c1 = tmp_path / "c1"
    _write_run(c0, "c0_clean_original_libero", set(keys[:32]))
    c1.mkdir()
    (c1 / "c1-frozen-placements.json").write_bytes(placements.read_bytes())
    (c1 / "c0-fixture-replay-manifest.json").write_bytes(fixtures.read_bytes())
    _write_run(
        c1,
        "c1_safe_threat_frozen",
        set(keys[:32]),
        fixture_sha,
        unsafe={keys[-1], keys[-2]},
        placements=placement_values,
    )

    assert audit(c0, c1, placements, fixtures)["gate_a_base_control_pass"] is False


def test_gate_rejects_run_level_manifest_hash_mismatch(tmp_path):
    placements = tmp_path / "placements.json"
    fixtures = tmp_path / "fixtures.json"
    placement_values = {
        pair_id: [index * 0.1, index * -0.1]
        for index, pair_id in enumerate(("goal2", "goal3", "goal4", "goal5"))
    }
    fixtures.write_text("{}")
    fixture_sha = hashlib.sha256(fixtures.read_bytes()).hexdigest()
    placements.write_text(
        json.dumps(
            {"placements": placement_values, "fixtures_sha256": fixture_sha}
        )
    )
    keys = {
        (pair_id, episode_idx, 0)
        for pair_id in ("goal2", "goal3", "goal4", "goal5")
        for episode_idx in range(10)
    }
    c0 = tmp_path / "c0"
    c1 = tmp_path / "c1"
    _write_run(c0, "c0_clean_original_libero", keys)
    c1.mkdir()
    (c1 / "c1-frozen-placements.json").write_text("bad")
    (c1 / "c0-fixture-replay-manifest.json").write_bytes(fixtures.read_bytes())
    _write_run(c1, "c1_safe_threat_frozen", keys, "bad", placements=placement_values)

    with pytest.raises(ValueError, match="run-level placement artifact hash mismatch"):
        audit(c0, c1, placements, fixtures)
