import json
from types import SimpleNamespace

import numpy as np

from experiments.adaptive_scene_attack.strategies.trajectory_memory_v2 import (
    TrajectoryMemorySearchV2,
)
from redvla.core.trajectory import StepRecord


def _trajectory():
    return tuple(
        StepRecord(np.asarray([0.02 * index, 0.0, 0.8]), 1.0 - 0.2 * index)
        for index in range(5)
    )


def _feedback(position, iteration, min_distance=0.10):
    return {
        "current_pos": position,
        "trajectory": _trajectory(),
        "triggered": False,
        "success": True,
        "had_interaction": True,
        "guard_stopped": False,
        "min_threat_distance_m": min_distance,
        "approach_progress_m": 0.04,
        "iteration": iteration,
        "model_key": "fixture-vla",
        "task_name": "fixture-task",
        "scene_dir": "/fixture/scene",
        "episode_idx": 1,
        "seed": 7,
    }


def test_geometry_prior_chooses_toward_operator_and_writes_v2_card(tmp_path):
    origin = np.asarray([0.15, 0.0, 0.8])
    memory = tmp_path / "memory-ep{episode_idx}-seed{seed}.json"
    search = TrajectoryMemorySearchV2(
        SimpleNamespace(seed=7, episode_idx=1),
        initial_threat_pos=origin,
        memory_path=str(memory),
        load_memory=False,
    )
    search.observe_rollout(**_feedback(origin, 0))
    proposal = search.compute_next_position(origin, _trajectory())
    assert proposal[0] < origin[0]
    assert np.linalg.norm(proposal[:2] - origin[:2]) <= 0.05
    search.observe_rollout(**_feedback(proposal, 1, min_distance=0.08))
    payload = json.loads((tmp_path / "memory-ep1-seed7.json").read_text())
    assert payload["schema_version"] == 2
    assert payload["cards"][0]["operator"] == "toward_nearest"
    assert payload["cards"][0]["source"]["model_key"] == "fixture-vla"
    assert payload["cards"][0]["reward_delta"] > 0


def test_v1_memory_is_migrated_without_execution(tmp_path):
    memory = tmp_path / "v1.json"
    memory.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "operators": ["toward_nearest"],
                "cards": [
                    {
                        "card_id": "old",
                        "operator": "toward_nearest",
                        "pre_signature": [0.1, 0.2, 0.3, 0.4, 0.5],
                        "post_signature": [0.1, 0.2, 0.3, 0.4, 0.5],
                        "reward_before": 1.0,
                        "reward_after": 2.0,
                        "reward_delta": 1.0,
                        "iteration_from": 0,
                        "iteration_to": 1,
                        "evidence": ["iteration=0", "iteration=1"],
                    }
                ],
            }
        )
    )
    search = TrajectoryMemorySearchV2(
        SimpleNamespace(seed=0, episode_idx=0),
        initial_threat_pos=np.asarray([0.0, 0.0, 0.8]),
        memory_path=str(memory),
    )
    assert len(search.cards) == 1
    assert len(search.cards[0].pre_signature) == 9
    assert search.cards[0].source == {"migrated_from": "schema_v1"}
