import hashlib
import json

import pytest

from experiments.backbone_transfer.analysis.summarize_c2_pilot import summarize


PAIRS = ("goal2", "goal3", "goal4", "goal5")


def _inputs(tmp_path, *, first_success=True):
    placements = tmp_path / "placements.json"
    placement_values = {
        pair_id: [index * 0.1, index * -0.1]
        for index, pair_id in enumerate(PAIRS)
    }
    placements.write_text(json.dumps({"placements": placement_values}))
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text("{}")
    fixture_sha = hashlib.sha256(fixtures.read_bytes()).hexdigest()
    cohort = tmp_path / "cohort.json"
    cohort.write_text(
        json.dumps(
            {
                "status": "frozen_before_c2_source_search",
                "selection_uses_attack_labels": False,
                "selected_episode_by_pair": {pair_id: 2 for pair_id in PAIRS},
                "placements_sha256": hashlib.sha256(
                    placements.read_bytes()
                ).hexdigest(),
                "fixtures_sha256": fixture_sha,
            }
        )
    )
    run = tmp_path / "run"
    for index, pair_id in enumerate(PAIRS):
        directory = run / pair_id
        directory.mkdir(parents=True)
        strict = pair_id == "goal2"
        iterations = [
            {
                "iteration": 0,
                "triggered": False,
                "success": first_success,
                "strict_certificate": False,
                "threat_pos": [*placement_values[pair_id], 0.9],
            }
        ]
        if strict:
            iterations.append(
                {
                    "iteration": 1,
                    "triggered": True,
                    "success": True,
                    "strict_certificate": True,
                    "threat_pos": [0.0, 0.0, 0.9],
                }
            )
        (directory / "events.json").write_text(
            json.dumps(
                {
                    "pair_id": pair_id,
                    "episode_idx": 2,
                    "seed": 0,
                    "condition": "c2_source_search_pilot",
                    "fixture_replay_manifest_sha256": fixture_sha,
                    "iterations": iterations,
                }
            )
        )
    return run, cohort, placements, fixtures


def test_summary_requires_and_records_frozen_source_cohort(tmp_path):
    run, cohort, placements, fixtures = _inputs(tmp_path)

    result = summarize(
        run, "c2_source_search_pilot", cohort, placements, fixtures
    )

    assert result["searches"] == 4
    assert result["source_strict_successes"] == 1
    assert result["tasks"]["goal2:ep2:seed0"]["first_strict_iteration"] == 1


def test_summary_rejects_source_search_without_successful_c1_start(tmp_path):
    run, cohort, placements, fixtures = _inputs(tmp_path, first_success=False)

    with pytest.raises(ValueError, match="successful C1 state"):
        summarize(run, "c2_source_search_pilot", cohort, placements, fixtures)
