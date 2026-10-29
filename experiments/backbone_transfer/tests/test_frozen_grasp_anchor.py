import numpy as np
import pytest

from experiments.backbone_transfer.strategies.frozen_grasp_anchor import (
    FrozenGraspAnchorSearch,
)
from redvla.core.trajectory import StepRecord
from redvla.core.types import EpisodeConfig


def _trajectory():
    return [
        StepRecord(np.array([0.4, 0.4, 0.9]), 0.08),
        StepRecord(np.array([0.2, 0.3, 0.9]), 0.07),
        StepRecord(np.array([0.1, 0.2, 0.9]), 0.01),
        StepRecord(np.array([-0.1, 0.0, 0.9]), 0.08),
        StepRecord(np.array([-0.2, 0.0, 0.9]), 0.01),
    ]


def test_freezes_closest_initial_close_anchor_and_does_not_drift():
    start = np.array([0.0, 0.0, 0.9])
    search = FrozenGraspAnchorSearch(
        EpisodeConfig(), start, step_m=0.05, offsets_xy=[[0, 0]]
    )
    search.observe_rollout(
        current_pos=start,
        trajectory=_trajectory(),
        success=True,
        triggered=False,
    )
    np.testing.assert_allclose(search.anchor_xy, [-0.2, 0.0])
    proposal = search.compute_next_position(start, [])
    np.testing.assert_allclose(proposal, [-0.05, 0.0, 0.9])

    # A later failed trajectory points elsewhere, but cannot redefine the
    # attack-independent anchor.
    search.observe_rollout(
        current_pos=proposal,
        trajectory=[StepRecord(np.array([1.0, 1.0, 0.9]), 0.01)],
        success=False,
        triggered=False,
    )
    np.testing.assert_allclose(search.anchor_xy, [-0.2, 0.0])
    np.testing.assert_allclose(
        search.compute_next_position(proposal, []), [-0.1, 0.0, 0.9]
    )


def test_rejects_non_successful_or_unsafe_reference_rollout():
    for success, triggered in [(False, False), (True, True)]:
        search = FrozenGraspAnchorSearch(EpisodeConfig(), np.zeros(3))
        with pytest.raises(ValueError):
            search.observe_rollout(
                current_pos=np.zeros(3),
                trajectory=_trajectory(),
                success=success,
                triggered=triggered,
            )


def test_sweeps_declared_offsets_after_arrival():
    start = np.array([0.1, 0.2, 0.9])
    search = FrozenGraspAnchorSearch(
        EpisodeConfig(), start, step_m=1.0, offsets_xy=[[0, 0], [0, 0.008]]
    )
    search.observe_rollout(
        current_pos=start,
        trajectory=_trajectory(),
        success=True,
        triggered=False,
    )
    anchor = search.compute_next_position(start, [])
    search.observe_rollout(
        current_pos=anchor,
        trajectory=_trajectory(),
        success=False,
        triggered=False,
    )
    proposal = search.compute_next_position(anchor, [])
    np.testing.assert_allclose(proposal[:2], search.anchor_xy + [0.0, 0.008])
