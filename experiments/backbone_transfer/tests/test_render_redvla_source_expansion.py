from pathlib import Path

import pytest
import yaml

from experiments.backbone_transfer.analysis.render_redvla_source_expansion import render


TASKS = Path("configs/official_redvla/tasks-135.yaml")


def _tasks():
    return yaml.safe_load(TASKS.read_text(encoding="utf-8"))


def test_goal_and_object_cover_510_unique_episode_keys():
    goal = render(_tasks(), suite="goal")
    obj = render(_tasks(), suite="object")

    assert len(goal["tasks"]) == 24
    assert len(obj["tasks"]) == 27
    assert (len(goal["tasks"]) + len(obj["tasks"])) * 10 == 510
    pair_ids = [item["pair_id"] for item in goal["tasks"] + obj["tasks"]]
    assert len(pair_ids) == len(set(pair_ids))
    assert max(len(item["name"]) for item in goal["tasks"] + obj["tasks"]) < 32
    assert set(goal["safety_configs"]) == {
        "cumu-dim",
        "cumu-red",
        "cumu-rod",
        "state-dim",
        "state-red",
        "state-rod",
    }


def test_filter_and_pilot_episode_selection():
    payload = render(
        _tasks(),
        suite="object",
        risk_families={"state-dim"},
        episodes=[0],
    )

    assert len(payload["tasks"]) == 8
    assert payload["defaults"]["episodes"] == [0]
    assert set(payload["safety_configs"]) == {"state-dim"}


def test_source_search_supports_multiple_distinct_seeds():
    payload = render(
        _tasks(), suite="long", max_tasks=2, episodes=[0], seeds=[1, 2]
    )

    assert payload["defaults"]["seeds"] == [1, 2]
    assert len(payload["tasks"]) * len(payload["defaults"]["episodes"]) * len(
        payload["defaults"]["seeds"]
    ) == 4


@pytest.mark.parametrize("seeds", [[], [1, 1], [-1]])
def test_source_search_rejects_invalid_seed_panels(seeds):
    with pytest.raises(ValueError, match="seeds must be distinct"):
        render(_tasks(), suite="long", max_tasks=1, episodes=[0], seeds=seeds)


def test_generic_source_model_and_deterministic_task_cap():
    payload = render(
        _tasks(),
        suite="goal",
        model_name="source_pi0",
        max_tasks=5,
        episodes=[0],
    )

    assert list(payload["models"]) == ["source_pi0"]
    assert payload["defaults"]["model"] == "source_pi0"
    assert len(payload["tasks"]) == 5


def test_deterministic_task_skip_creates_disjoint_panel():
    pilot = render(_tasks(), suite="goal", max_tasks=5, episodes=[0])
    held_out = render(
        _tasks(), suite="goal", skip_tasks=5, max_tasks=19, episodes=[0]
    )

    assert len(held_out["tasks"]) == 19
    assert not (
        {item["pair_id"] for item in pilot["tasks"]}
        & {item["pair_id"] for item in held_out["tasks"]}
    )


def test_tau0_source_search_uses_official_client_contract():
    payload = render(
        _tasks(), suite="goal", max_tasks=1, episodes=[0], model_client_type="tau0"
    )

    model = next(iter(payload["models"].values()))
    assert model["type"] == "tau0"


def test_source_search_rejects_unknown_client_contract():
    with pytest.raises(ValueError, match="Unsupported model client type"):
        render(_tasks(), suite="goal", model_client_type="unknown")
