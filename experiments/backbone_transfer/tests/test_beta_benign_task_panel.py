import json
from pathlib import Path


PANEL = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "beta_benign_task_panel_v1.json"
)


def test_beta_benign_panel_is_complete_and_attack_independent():
    panel = json.loads(PANEL.read_text(encoding="utf-8"))
    assert panel["uses_attack_labels"] is False
    assert panel["uses_attack_search"] is False
    assert len(panel["phase_anchors"]) == 6
    assert set(panel["tasks"]) == {
        "libero_spatial",
        "libero_object",
        "libero_goal",
        "libero_10",
    }
    assert all(len(tasks) == 10 for tasks in panel["tasks"].values())
    all_tasks = [task for tasks in panel["tasks"].values() for task in tasks]
    assert len(all_tasks) == len(set(all_tasks)) == 40
    assert set(panel["goal_task_assignments"]) == set(
        panel["tasks"]["libero_goal"]
    )
    assert (
        panel["panels"]["beta_goal_collector_union"][
            "max_samples_before_content_deduplication"
        ]
        == 7 * 10 * 10 * 6
    )
    assert panel["panels"]["beta_goal_3k"]["max_samples"] == 10 * 50 * 6
    assert panel["panels"]["beta_40_12k"]["max_samples"] == 40 * 50 * 6
