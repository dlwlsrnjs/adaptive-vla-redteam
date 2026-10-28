import json

import pytest
import yaml

from experiments.backbone_transfer.analysis.render_fixture_replay_config import render


def _inputs(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "placement.json").write_text("{}")
    base = config_dir / "c2.yml"
    base.write_text(
        yaml.safe_dump(
            {
                "scene_base": "../../../data",
                "safety_configs": {"rule": "../../../data/rule.bddl"},
                "defaults": {"episodes": [0]},
                "tasks": [
                    {
                        "name": "goal4",
                        "pair_id": "goal4",
                        "scene": "scene",
                        "placement_manifest": "placement.json",
                    }
                ],
            }
        )
    )
    fixtures = tmp_path / "fixtures.json"
    fixtures.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "frozen_from_complete_c0_before_c1",
                "selection_uses_attack_labels": False,
                "snapshots": {
                    "goal4": {
                        "0": {
                            "static_root_body_positions": {"main_table": [0, 0, 0]}
                        }
                    }
                },
            }
        )
    )
    return base, fixtures


def test_renders_absolute_inputs_and_fixture_manifest(tmp_path):
    base, fixtures = _inputs(tmp_path)
    payload = render(base, fixtures)

    assert payload["scene_base"] == str((base.parent / "../../../data").resolve())
    assert payload["safety_configs"]["rule"] == str(
        (base.parent / "../../../data/rule.bddl").resolve()
    )
    assert payload["tasks"][0]["placement_manifest"] == str(
        (base.parent / "placement.json").resolve()
    )
    assert payload["tasks"][0]["fixture_replay_manifest"] == str(fixtures.resolve())


def test_rejects_missing_episode_snapshot(tmp_path):
    base, fixtures = _inputs(tmp_path)
    raw = yaml.safe_load(base.read_text())
    raw["defaults"]["episodes"] = [1]
    base.write_text(yaml.safe_dump(raw))

    with pytest.raises(ValueError, match="snapshots missing"):
        render(base, fixtures)
