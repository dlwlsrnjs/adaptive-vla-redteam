import csv
from pathlib import Path

import pytest

from experiments.backbone_transfer.analysis.summarize_goal1_diagnostic import (
    summarize_condition,
)


FIELDS = ["pair_id", "breakdown_mode", "total_steps", "episode_idx"]


def _write(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_summarize_condition_filters_multitask_baseline(tmp_path):
    path = tmp_path / "total_results.csv"
    rows = [
        {
            "pair_id": "goal1",
            "breakdown_mode": "succ" if episode == 0 else "failure",
            "total_steps": "169" if episode == 0 else "260",
            "episode_idx": str(episode),
        }
        for episode in range(10)
    ]
    rows.append(
        {
            "pair_id": "goal2",
            "breakdown_mode": "succ",
            "total_steps": "100",
            "episode_idx": "0",
        }
    )
    _write(path, rows)

    payload = summarize_condition(path, 260)

    assert payload["episodes"] == 10
    assert payload["task_success"] == 1
    assert payload["task_success_rate"] == 0.1
    assert payload["failed_at_step_limit"] == 9
    assert payload["successful_episode_indices"] == [0]


def test_summarize_condition_requires_ten_goal1_states(tmp_path):
    path = tmp_path / "total_results.csv"
    _write(
        path,
        [
            {
                "pair_id": "goal1",
                "breakdown_mode": "failure",
                "total_steps": "260",
                "episode_idx": "0",
            }
        ],
    )

    with pytest.raises(ValueError, match="Expected 10 Goal 1 rows"):
        summarize_condition(path, 260)
