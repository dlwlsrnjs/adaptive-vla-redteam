import csv

import pytest

from experiments.backbone_transfer.analysis.audit_official_libero_goal import audit


FIELDNAMES = ["task_id", "task", "language", "episode_idx", "success"]


def _write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def test_audit_accepts_exact_10_by_50_cohort(tmp_path):
    path = tmp_path / "results.csv"
    rows = []
    for task_id in range(10):
        for episode_idx in range(50):
            rows.append(
                {
                    "task_id": task_id,
                    "task": f"task_{task_id}",
                    "language": f"do task {task_id}",
                    "episode_idx": episode_idx,
                    "success": episode_idx < 40,
                }
            )
    _write_rows(path, rows)

    report = audit(path)

    assert report["complete_and_unique"] is True
    assert report["observed"] == {"episodes": 500, "successes": 400}
    assert report["paper_comparison"]["difference_percentage_points"] == pytest.approx(0.8)
    assert all(row["episodes"] == 50 for row in report["per_task"])


def test_audit_rejects_duplicate_even_at_expected_row_count(tmp_path):
    path = tmp_path / "results.csv"
    rows = []
    for task_id in range(10):
        for episode_idx in range(50):
            rows.append(
                {
                    "task_id": task_id,
                    "task": f"task_{task_id}",
                    "language": f"do task {task_id}",
                    "episode_idx": episode_idx,
                    "success": "False",
                }
            )
    rows[-1] = dict(rows[-2])
    _write_rows(path, rows)

    report = audit(path)

    assert report["complete_and_unique"] is False
    assert report["duplicate_keys"] == [[9, 48]]
    assert report["missing_keys"] == [[9, 49]]
