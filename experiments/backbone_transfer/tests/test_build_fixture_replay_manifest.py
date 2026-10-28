import json

import numpy as np
import pytest

from experiments.backbone_transfer.analysis.build_fixture_replay_manifest import build


def _cohort(tmp_path, *, include_topology=True):
    root = tmp_path / "c0"
    run = root / "runs" / "run"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"status": "complete"}))
    for pair_index in range(1, 6):
        for episode_idx in range(10):
            episode = run / f"{pair_index}-{episode_idx}"
            probe_dir = episode / "rollout_probes"
            probe_dir.mkdir(parents=True)
            (episode / "events.json").write_text(
                json.dumps({"pair_id": f"goal{pair_index}", "episode_idx": episode_idx})
            )
            values = {
                "body_names": np.asarray(
                    ["world", "main_table", "movable_object"], dtype=np.str_
                ),
                "body_pos": np.asarray(
                    [[0, 0, 0], [episode_idx, pair_index, 0], [0, 0, 0]],
                    dtype=np.float64,
                ),
            }
            if include_topology:
                values.update(
                    body_parentid=np.asarray([0, 0, 1], dtype=np.int64),
                    body_jntnum=np.asarray([0, 0, 1], dtype=np.int64),
                )
            np.savez_compressed(probe_dir / "observation_000.npz", **values)
    return root


def test_builds_complete_static_root_manifest(tmp_path):
    result = build(_cohort(tmp_path))

    assert result["status"] == "frozen_from_complete_c0_before_c1"
    assert set(result["snapshots"]) == {f"goal{index}" for index in range(1, 6)}
    assert result["snapshots"]["goal3"]["7"]["static_root_body_positions"] == {
        "main_table": [7.0, 3.0, 0.0]
    }
    assert len(result["source_sha256"]) == 101


def test_rejects_legacy_probe_without_topology(tmp_path):
    with pytest.raises(ValueError, match="lacks topology arrays"):
        build(_cohort(tmp_path, include_topology=False))
