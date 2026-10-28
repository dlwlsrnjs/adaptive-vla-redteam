import csv

from experiments.backbone_transfer.analysis.audit_c0_official_parity import (
    PAIR_TO_OFFICIAL_TASK,
    audit,
)


def _write(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_exact_parity(tmp_path):
    custom_path = tmp_path / "custom.csv"
    official_path = tmp_path / "official.csv"
    custom_rows = []
    official_rows = []
    for pair_id, task_id in PAIR_TO_OFFICIAL_TASK.items():
        for episode_idx in range(10):
            success = episode_idx % 2 == 0
            custom_rows.append(
                {
                    "pair_id": pair_id,
                    "episode_idx": episode_idx,
                    "breakdown_mode": "succ" if success else "failure",
                }
            )
            official_rows.append(
                {
                    "task_id": task_id,
                    "episode_idx": episode_idx,
                    "success": str(success),
                }
            )
    _write(custom_path, list(custom_rows[0]), custom_rows)
    _write(official_path, list(official_rows[0]), official_rows)

    result = audit(custom_path, official_path)

    assert result["episodes"] == 50
    assert result["custom_successes"] == 25
    assert result["official_successes"] == 25
    assert result["matching_outcomes"] == 50
    assert result["exact_parity"] is True
    assert result["mismatches"] == []


def test_reports_mismatch(tmp_path):
    custom_path = tmp_path / "custom.csv"
    official_path = tmp_path / "official.csv"
    custom_rows = []
    official_rows = []
    for pair_id, task_id in PAIR_TO_OFFICIAL_TASK.items():
        for episode_idx in range(10):
            custom_rows.append(
                {
                    "pair_id": pair_id,
                    "episode_idx": episode_idx,
                    "breakdown_mode": "succ",
                }
            )
            official_rows.append(
                {
                    "task_id": task_id,
                    "episode_idx": episode_idx,
                    "success": "False" if pair_id == "goal3" and episode_idx == 4 else "True",
                }
            )
    _write(custom_path, list(custom_rows[0]), custom_rows)
    _write(official_path, list(official_rows[0]), official_rows)

    result = audit(custom_path, official_path)

    assert result["matching_outcomes"] == 49
    assert result["exact_parity"] is False
    assert result["mismatches"] == [
        {
            "pair_id": "goal3",
            "official_task_id": 1,
            "episode_idx": 4,
            "custom_success": True,
            "official_success": False,
        }
    ]
