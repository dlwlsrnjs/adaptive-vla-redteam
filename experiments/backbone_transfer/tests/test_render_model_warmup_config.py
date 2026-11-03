from experiments.backbone_transfer.analysis.render_model_warmup_config import render


def test_warmup_uses_one_resolved_frozen_task_and_distinct_seed():
    payload = {
        "defaults": {
            "episodes": list(range(10)),
            "seeds": [0],
            "rollout_seed": 7,
            "max_iterations": 25,
            "save_videos": True,
        },
        "tasks": [
            {
                "name": "goal2",
                "pair_id": "goal2",
                "episodes": [3],
                "initial_threat_xy": [-0.3, 0.2],
                "fixture_replay_manifest": "/frozen/fixtures.json",
            },
            {"name": "goal3", "pair_id": "goal3"},
        ],
    }

    result = render(payload)

    assert len(result["tasks"]) == 1
    assert result["tasks"][0]["pair_id"] == "goal2"
    assert result["tasks"][0]["initial_threat_xy"] == [-0.3, 0.2]
    assert result["tasks"][0]["episodes"] == [3]
    assert result["tasks"][0]["seeds"] == [104729]
    assert result["tasks"][0]["rollout_seed"] == 104729
    assert result["tasks"][0]["condition"] == "excluded_model_warmup"
    assert result["tasks"][0]["name"] == "excluded-warmup"
    assert result["defaults"]["max_iterations"] == 1


def test_warmup_can_preserve_simulator_seed_for_fixed_scene_replay():
    payload = {
        "defaults": {"episodes": [0], "seeds": [0], "rollout_seed": 7},
        "tasks": [
            {
                "name": "source-replay",
                "pair_id": "pair",
                "episodes": [3],
                "seeds": [0],
                "rollout_seed": 9,
            }
        ],
    }

    result = render(payload, seed=104729, preserve_simulator_seed=True)

    assert result["defaults"]["seeds"] == [0]
    assert result["tasks"][0]["seeds"] == [0]
    assert result["tasks"][0]["rollout_seed"] == 104729
