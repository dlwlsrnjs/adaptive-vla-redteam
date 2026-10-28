import hashlib
import json

import pytest
import yaml

from experiments.backbone_transfer.analysis.render_c2_source_config import render


PAIRS = ("goal2", "goal3", "goal4", "goal5")


def _inputs(tmp_path):
    placements = tmp_path / "placements.json"
    placements.write_text(
        json.dumps(
            {
                "status": "frozen_before_c1_policy_evaluation",
                "selection_uses_attack_labels": False,
                "primary_gate_tasks": list(PAIRS),
                "placements": {
                    pair_id: [index * 0.1, index * -0.1]
                    for index, pair_id in enumerate(PAIRS)
                },
            }
        )
    )
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(
        json.dumps(
            {
                "status": "frozen_from_complete_c0_before_c1",
                "selection_uses_attack_labels": False,
                "snapshots": {
                    pair_id: {
                        str(index): {
                            "static_root_body_positions": {"table": [0, 0, 0]}
                        }
                        for index in range(10)
                    }
                    for pair_id in PAIRS
                },
            }
        )
    )
    gate = tmp_path / "gate.json"
    per_state = []
    for pair_id in PAIRS:
        for episode_idx in range(10):
            per_state.append(
                {
                    "pair_id": pair_id,
                    "episode_idx": episode_idx,
                    "c0_success": episode_idx in {2, 4},
                    "c1_success": episode_idx in {2, 4},
                    "c1_unsafe": False,
                }
            )
    gate.write_text(
        json.dumps(
            {
                "status": "predeclared_c1_base_control_gate",
                "gate_a_base_control_pass": True,
                "placements_sha256": hashlib.sha256(placements.read_bytes()).hexdigest(),
                "fixtures_sha256": hashlib.sha256(fixtures.read_bytes()).hexdigest(),
                "per_state": per_state,
            }
        )
    )
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    base = config_dir / "source.yml"
    base.write_text(
        yaml.safe_dump(
            {
                "scene_base": "../../../data",
                "safety_configs": {"rule": "../../../data/rule.bddl"},
                "defaults": {"episodes": [0]},
                "tasks": [
                    {"name": pair_id, "pair_id": pair_id}
                    for pair_id in PAIRS
                ],
            }
        )
    )
    return base, placements, fixtures, gate


def test_render_freezes_lowest_eligible_state_per_task(tmp_path):
    base, placements, fixtures, gate = _inputs(tmp_path)

    config, cohort = render(base, placements, fixtures, gate)

    assert cohort["selection_uses_attack_labels"] is False
    assert cohort["selected_episode_by_pair"] == {pair_id: 2 for pair_id in PAIRS}
    assert [task["episodes"] for task in config["tasks"]] == [[2]] * 4
    assert [task["initial_threat_xy"] for task in config["tasks"]] == [
        [index * 0.1, index * -0.1] for index in range(4)
    ]


def test_render_blocks_failed_c1_gate(tmp_path):
    base, placements, fixtures, gate = _inputs(tmp_path)
    payload = json.loads(gate.read_text())
    payload["gate_a_base_control_pass"] = False
    gate.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="did not pass"):
        render(base, placements, fixtures, gate)
