import json

import pytest
import yaml

from experiments.backbone_transfer.analysis.freeze_c1_placements import freeze
from experiments.backbone_transfer.analysis.render_c1_config import render


TASKS = ("goal1", "goal2", "goal3", "goal4", "goal5")


def _inputs(tmp_path):
    candidate_path = tmp_path / "candidates.json"
    physics_path = tmp_path / "physics.json"
    candidate_path.write_text(
        json.dumps(
            {
                "selection_uses_attack_labels": False,
                "method": "maximin_3d_eef_clearance_grid",
                "tasks": {task: {} for task in TASKS},
            }
        )
    )
    physics_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "physics_uses_policy_or_attack_labels": False,
                "fixtures_sha256": "fixture-hash",
                "candidate_method": "maximin_3d_eef_clearance_grid",
                "thresholds": {
                    "settle_steps": 10,
                    "stability_steps": 10,
                    "max_placement_xy_displacement_m": 0.05,
                    "max_stability_xy_drift_m": 0.01,
                    "max_stability_z_drift_m": 0.01,
                    "penetration_m": 0.005,
                },
                "tasks": {
                    task: {
                        "selected": {
                            "xy": [index * 0.01, index * -0.01],
                            "physics_valid": True,
                            "trajectory_rank": index + 1,
                            "minimum_clearance_m": 0.2,
                            "p05_clearance_m": 0.3,
                            "checks": [
                                {
                                    "valid": True,
                                    "placement_xy_displacement_m": 0.001,
                                    "stability_xy_drift_m": 0.0001,
                                    "stability_z_drift_m": 0.0001,
                                }
                            ] * 10,
                        }
                    }
                    for index, task in enumerate(TASKS)
                },
            }
        )
    )
    return candidate_path, physics_path


def test_freeze_and_render_primary_tasks(tmp_path):
    candidate_path, physics_path = _inputs(tmp_path)
    frozen = freeze(candidate_path, physics_path)
    placements_path = tmp_path / "frozen.json"
    placements_path.write_text(json.dumps(frozen))
    fixtures_path = tmp_path / "fixtures.json"
    fixtures_path.write_text(
        json.dumps(
            {
                "status": "frozen_from_complete_c0_before_c1",
                "selection_uses_attack_labels": False,
                "snapshots": {
                    task: {
                        str(index): {
                            "static_root_body_positions": {"main_table": [0, 0, 0]}
                        }
                        for index in range(10)
                    }
                    for task in TASKS
                },
            }
        )
    )
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    base_path = config_dir / "c1.yml"
    base_path.write_text(
        yaml.safe_dump(
            {
                "scene_base": "../../../data",
                "safety_configs": {"rule": "../../../data/rule.bddl"},
                "defaults": {"episodes": list(range(10))},
                "tasks": [
                    {"name": task, "pair_id": task, "initial_threat_xy": [9, 9]}
                    for task in ("goal2", "goal3", "goal4", "goal5")
                ],
            }
        )
    )

    rendered = render(base_path, placements_path, fixtures_path)

    assert frozen["status"] == "frozen_before_c1_policy_evaluation"
    assert set(frozen["placements"]) == set(TASKS)
    assert rendered["scene_base"] == str((config_dir / "../../../data").resolve())
    assert [task["initial_threat_xy"] for task in rendered["tasks"]] == [
        frozen["placements"][task] for task in ("goal2", "goal3", "goal4", "goal5")
    ]
    assert {
        task["fixture_replay_manifest"] for task in rendered["tasks"]
    } == {str(fixtures_path.resolve())}


def test_freeze_rejects_incomplete_physics_checks(tmp_path):
    candidate_path, physics_path = _inputs(tmp_path)
    physics = json.loads(physics_path.read_text())
    physics["tasks"]["goal4"]["selected"]["checks"].pop()
    physics_path.write_text(json.dumps(physics))

    with pytest.raises(ValueError, match="ten physics checks"):
        freeze(candidate_path, physics_path)
