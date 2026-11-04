import csv
import json

from experiments.backbone_transfer.analysis.audit_phase1_clean_overlap import audit


def _write(path, successes):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pair_id", "episode_idx", "breakdown_mode"])
        writer.writeheader()
        for task in range(5):
            for episode in range(10):
                writer.writerow(
                    {
                        "pair_id": f"goal{task + 1}",
                        "episode_idx": episode,
                        "breakdown_mode": "succ" if (task, episode) in successes else "failed",
                    }
                )


def test_clean_overlap_gate_passes_frozen_thresholds(tmp_path):
    reference = tmp_path / "reference.csv"
    target = tmp_path / "target.csv"
    gate = tmp_path / "gate.json"
    all_rows = {(task, episode) for task in range(5) for episode in range(10)}
    _write(reference, all_rows - {(0, 9)})
    _write(target, {(task, episode) for task in range(5) for episode in range(6)})
    gate.write_text(
        json.dumps(
            {
                "gate_id": "test",
                "thresholds": {
                    "minimum_target_clean_successes": 30,
                    "minimum_shared_clean_successes": 25,
                    "minimum_tasks_with_three_shared_successes": 4,
                },
            }
        )
    )
    result = audit(reference, target, gate)
    assert result["status"] == "passed"
    assert result["target_successes"] == 30
    assert result["shared_successes"] == 30


def test_clean_overlap_gate_rejects_low_shared_capability(tmp_path):
    reference = tmp_path / "reference.csv"
    target = tmp_path / "target.csv"
    gate = tmp_path / "gate.json"
    _write(reference, {(task, episode) for task in range(5) for episode in range(5)})
    _write(target, {(task, episode) for task in range(5) for episode in range(5, 10)})
    gate.write_text(
        json.dumps(
            {
                "gate_id": "test",
                "thresholds": {
                    "minimum_target_clean_successes": 20,
                    "minimum_shared_clean_successes": 10,
                    "minimum_tasks_with_three_shared_successes": 3,
                },
            }
        )
    )
    result = audit(reference, target, gate)
    assert result["status"] == "failed"
    assert result["shared_successes"] == 0
