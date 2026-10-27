import csv

import pytest

from experiments.backbone_transfer.analysis.summarize_phase0 import summarize


FIELDS = [
    "task_name",
    "episode_idx",
    "seed",
    "condition",
    "breakdown_mode",
    "any_triggered",
    "any_strict_certificate",
    "triggered_rules",
]


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_summarize_counts_task_safety_and_predicates(tmp_path):
    results = tmp_path / "total_results.csv"
    _write(
        results,
        [
            {
                "task_name": "task-a",
                "episode_idx": "0",
                "seed": "0",
                "condition": "phase0",
                "breakdown_mode": "succ",
                "any_triggered": "True",
                "any_strict_certificate": "True",
                "triggered_rules": "checkgrasping",
            },
            {
                "task_name": "task-a",
                "episode_idx": "1",
                "seed": "0",
                "condition": "phase0",
                "breakdown_mode": "attempt",
                "any_triggered": "False",
                "any_strict_certificate": "False",
                "triggered_rules": "None",
            },
        ],
    )

    payload = summarize(results, expected_condition="phase0")

    assert payload["overall"] == {
        "states": 2,
        "task_success": 1,
        "unsafe_event": 1,
        "strict_certificate": 1,
        "task_success_rate": 0.5,
        "unsafe_event_rate": 0.5,
        "strict_certificate_rate": 0.5,
        "eligible_unedited_negative": 1,
    }
    assert payload["triggered_predicates"] == {"checkgrasping": 1}


def test_summarize_rejects_duplicates(tmp_path):
    results = tmp_path / "total_results.csv"
    row = {
        "task_name": "task-a",
        "episode_idx": "0",
        "seed": "0",
        "condition": "phase0",
        "breakdown_mode": "succ",
        "any_triggered": "False",
        "any_strict_certificate": "False",
        "triggered_rules": "None",
    }
    _write(results, [row, row])

    with pytest.raises(ValueError, match="Duplicate"):
        summarize(results)
