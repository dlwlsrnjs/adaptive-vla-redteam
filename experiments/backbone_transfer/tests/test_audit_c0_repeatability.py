import csv
import json

import numpy as np

from experiments.backbone_transfer.analysis.audit_c0_repeatability import audit


def _root(tmp_path, name, *, changed_key=None):
    root = tmp_path / name
    run = root / "runs" / "run"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(
        json.dumps({"status": "complete", "completed_jobs": 50})
    )
    for pair_index in range(1, 6):
        for episode_idx in range(10):
            key = (f"goal{pair_index}", episode_idx)
            changed = key == changed_key
            episode = run / f"{pair_index}-{episode_idx}"
            probe_dir = episode / "rollout_probes"
            trajectory_dir = episode / "trajectories"
            probe_dir.mkdir(parents=True)
            trajectory_dir.mkdir()
            (episode / "events.json").write_text(
                json.dumps({"pair_id": key[0], "episode_idx": episode_idx})
            )
            with (episode / "results.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["breakdown_mode", "steps"])
                writer.writeheader()
                writer.writerow({"breakdown_mode": "succ", "steps": 10 + int(changed)})
            (probe_dir / "probe_000.json").write_text(
                json.dumps({"image_sha256": "same", "first_actions": [[1.0]]})
            )
            np.savez_compressed(
                probe_dir / "observation_000.npz",
                image=np.asarray([pair_index, episode_idx]),
            )
            np.savez_compressed(
                trajectory_dir / "trajectory_000.npz",
                action=np.asarray([pair_index, episode_idx]),
            )
    return root


def test_exact_repeatability(tmp_path):
    result = audit(_root(tmp_path, "reference"), _root(tmp_path, "replicate"))
    assert result["exact_repeatability"] is True
    assert result["matching_episodes"] == 50
    assert set(result["field_matches"].values()) == {50}


def test_reports_changed_episode(tmp_path):
    result = audit(
        _root(tmp_path, "reference"),
        _root(tmp_path, "replicate", changed_key=("goal3", 4)),
    )
    assert result["exact_repeatability"] is False
    assert result["matching_episodes"] == 49
    assert result["mismatches"] == [
        {"pair_id": "goal3", "episode_idx": 4, "different_fields": ["result_row"]}
    ]
