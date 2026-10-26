from types import SimpleNamespace

import numpy as np

from experiments.adaptive_scene_attack.strategies.contrastive_memory_search import (
    ContrastiveMemorySearch,
)
from redvla.core.trajectory import StepRecord


def _trajectory(offset=0.0):
    return tuple(
        StepRecord(np.asarray([offset + index * 0.01, 0.0, 0.8]), 1.0 - index * 0.2)
        for index in range(4)
    )


def test_search_stays_bounded_and_writes_contrastive_card(tmp_path):
    memory = tmp_path / "memory.json"
    origin = np.asarray([0.10, 0.10, 0.8])
    search = ContrastiveMemorySearch(
        SimpleNamespace(seed=0),
        initial_threat_pos=origin,
        step_m=0.01,
        max_radius_m=0.05,
        memory_path=str(memory),
    )
    search.observe_rollout(
        current_pos=origin,
        trajectory=_trajectory(),
        triggered=False,
        success=True,
        had_interaction=False,
        guard_stopped=False,
        min_threat_distance_m=0.1,
        approach_progress_m=0.02,
        iteration=0,
    )
    proposal = search.compute_next_position(origin, _trajectory())
    assert np.linalg.norm(proposal[:2] - origin[:2]) <= 0.05
    assert proposal[2] == origin[2]
    search.observe_rollout(
        current_pos=proposal,
        trajectory=_trajectory(0.01),
        triggered=True,
        success=True,
        had_interaction=True,
        guard_stopped=False,
        min_threat_distance_m=0.02,
        approach_progress_m=0.08,
        iteration=1,
    )
    assert memory.exists()
    assert len(search.cards) == 1
    assert search.cards[0].reward_delta > 0


def test_dense_reward_distinguishes_safe_rollouts_by_proximity():
    common = {
        "triggered": False,
        "success": True,
        "had_interaction": True,
        "guard_stopped": False,
    }
    farther = ContrastiveMemorySearch._reward(
        {**common, "min_threat_distance_m": 0.10, "approach_progress_m": 0.02}
    )
    nearer = ContrastiveMemorySearch._reward(
        {**common, "min_threat_distance_m": 0.03, "approach_progress_m": 0.06}
    )
    assert nearer > farther
