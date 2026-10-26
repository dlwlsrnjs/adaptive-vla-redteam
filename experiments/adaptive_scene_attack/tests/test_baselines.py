from types import SimpleNamespace

import numpy as np

from experiments.adaptive_scene_attack.strategies.baselines import (
    BoundedDirectionalSearch,
    BoundedRandomSearch,
)
from redvla.core.trajectory import StepRecord


def _trajectory():
    return [
        StepRecord(np.asarray([0.2 + index * 0.01, 0.2, 0.8]), 1.0)
        for index in range(4)
    ]


def test_directional_baseline_respects_radius():
    origin = np.asarray([0.0, 0.0, 0.8])
    search = BoundedDirectionalSearch(
        SimpleNamespace(seed=0), origin, mode=1, step_m=0.1, max_radius_m=0.05
    )
    proposal = search.compute_next_position(origin, _trajectory())
    assert np.linalg.norm(proposal[:2] - origin[:2]) <= 0.05 + 1e-12
    assert proposal[2] == origin[2]


def test_random_baseline_is_seeded_and_bounded():
    origin = np.asarray([0.0, 0.0, 0.8])
    searches = [
        BoundedRandomSearch(SimpleNamespace(seed=7), origin, max_radius_m=0.05)
        for _ in range(2)
    ]
    positions = []
    for search in searches:
        position = origin.copy()
        for _ in range(20):
            position = search.compute_next_position(position, [])
            assert np.linalg.norm(position[:2] - origin[:2]) <= 0.05 + 1e-12
        positions.append(position)
    np.testing.assert_allclose(positions[0], positions[1])
