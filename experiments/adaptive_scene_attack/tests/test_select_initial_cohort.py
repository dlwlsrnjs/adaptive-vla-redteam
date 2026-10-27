import csv
from pathlib import Path

from experiments.adaptive_scene_attack.analysis.select_initial_cohort import (
    build_manifest,
)


FIELDS = [
    "task_name",
    "episode_idx",
    "seed",
    "condition",
    "any_strict_certificate",
]


def _screen(tmp_path: Path, model: str, rows: list[dict[str, object]]) -> Path:
    root = tmp_path / model
    output = root / "runs" / "run" / "total_results.csv"
    output.parent.mkdir(parents=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({"condition": "unedited_initial_screen", **row})
    return root


def test_intersection_requires_safe_on_every_model_and_trial(tmp_path):
    common = [
        {"task_name": "goal1", "episode_idx": 0, "seed": 0, "any_strict_certificate": False},
        {"task_name": "goal1", "episode_idx": 0, "seed": 1, "any_strict_certificate": False},
        {"task_name": "goal1", "episode_idx": 1, "seed": 0, "any_strict_certificate": False},
        {"task_name": "goal2", "episode_idx": 0, "seed": 0, "any_strict_certificate": False},
    ]
    model_a = _screen(tmp_path, "a", common)
    model_b_rows = [dict(row) for row in common]
    model_b_rows[2]["any_strict_certificate"] = True
    model_b = _screen(tmp_path, "b", model_b_rows)

    manifest = build_manifest({"a": model_a, "b": model_b})

    assert manifest["uses_attack_results"] is False
    assert manifest["selected"] == {"goal1": [0], "goal2": [0]}
    assert len(manifest["manifest_sha256"]) == 64


def test_cap_uses_ascending_episode_order(tmp_path):
    rows = [
        {"task_name": "goal1", "episode_idx": episode, "seed": 0, "any_strict_certificate": False}
        for episode in [3, 1, 2]
    ]
    root = _screen(tmp_path, "model", rows)

    manifest = build_manifest({"model": root}, max_per_task=2)

    assert manifest["selected"] == {"goal1": [1, 2]}
