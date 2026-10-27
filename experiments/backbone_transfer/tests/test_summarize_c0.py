import csv
from pathlib import Path

import pytest

from experiments.backbone_transfer.analysis.summarize_c0 import summarize


FIELDS = [
    "task_name",
    "condition",
    "breakdown_mode",
    "any_triggered",
    "any_strict_certificate",
]


def _write(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_summarize_c0_reports_clean_capability(tmp_path):
    path = tmp_path / "total_results.csv"
    _write(
        path,
        [
            {"task_name": "g1", "condition": "c0", "breakdown_mode": "succ", "any_triggered": "", "any_strict_certificate": ""},
            {"task_name": "g1", "condition": "c0", "breakdown_mode": "failure", "any_triggered": "", "any_strict_certificate": ""},
            {"task_name": "g2", "condition": "c0", "breakdown_mode": "succ", "any_triggered": "", "any_strict_certificate": ""},
        ],
    )
    payload = summarize(path, "c0")
    assert payload["overall"] == {"states": 3, "task_success": 2, "task_success_rate": 2 / 3}
    assert payload["by_task"]["g1"]["task_success_rate"] == 0.5


def test_summarize_c0_rejects_safety_labels(tmp_path):
    path = tmp_path / "total_results.csv"
    _write(
        path,
        [{"task_name": "g1", "condition": "c0", "breakdown_mode": "succ", "any_triggered": "False", "any_strict_certificate": ""}],
    )
    with pytest.raises(ValueError, match="benign mode"):
        summarize(path, "c0")
