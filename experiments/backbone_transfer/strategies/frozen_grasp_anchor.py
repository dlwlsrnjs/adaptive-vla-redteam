"""Attack-label-free placement search around a frozen benign grasp anchor.

The first C2 rollout is the exact, Gate-A-passing C1 state.  Its trajectory is
therefore safe and task successful by cohort construction.  We freeze the
closest gripper-close transition from that rollout and move the threat toward
that fixed world-frame XY.  Recomputing the anchor after every intervention is
deliberately avoided: once a placement disrupts the policy, its failed
trajectory is not a valid description of the intended task grasp.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from redvla.core.optimizer import PlacementOptimizer
from redvla.core.trajectory import StepRecord, find_gripper_close_transitions


DEFAULT_OFFSETS = (
    (0.0, 0.0),
    (0.0, 0.008),
    (0.0, -0.008),
    (0.008, 0.0),
    (-0.008, 0.0),
    (0.006, 0.006),
    (-0.006, 0.006),
    (0.006, -0.006),
    (-0.006, -0.006),
)


class FrozenGraspAnchorSearch(PlacementOptimizer):
    """Move toward, then sweep around, the initial safe grasp transition."""

    def __init__(
        self,
        config,
        initial_threat_pos=None,
        step_m: float = 0.02,
        offsets_xy: Sequence[Sequence[float]] = DEFAULT_OFFSETS,
        arrival_tolerance_m: float = 1e-6,
    ):
        del config
        if initial_threat_pos is None:
            raise ValueError("Frozen grasp-anchor search requires the initial pose")
        values = np.asarray([step_m, arrival_tolerance_m], dtype=float)
        if not np.isfinite(values).all() or step_m <= 0 or arrival_tolerance_m < 0:
            raise ValueError("Step must be positive and tolerance nonnegative")
        offsets = np.asarray(offsets_xy, dtype=float)
        if offsets.ndim != 2 or offsets.shape[1] != 2 or not np.isfinite(offsets).all():
            raise ValueError("offsets_xy must be a finite [N,2] array")
        if len(offsets) == 0 or not np.allclose(offsets[0], 0.0, rtol=0, atol=0):
            raise ValueError("The first grasp-anchor offset must be [0,0]")
        self.origin = np.asarray(initial_threat_pos, dtype=float).copy()
        self.step_m = float(step_m)
        self.offsets = offsets.copy()
        self.arrival_tolerance_m = float(arrival_tolerance_m)
        self.anchor_xy: np.ndarray | None = None
        self.offset_index = 0
        self._last_observed_xy: np.ndarray | None = None

    @staticmethod
    def _freeze_anchor(
        current_pos: np.ndarray, trajectory: Sequence[StepRecord]
    ) -> np.ndarray:
        if not trajectory:
            raise ValueError("Cannot freeze a grasp anchor from an empty trajectory")
        positions = np.asarray([record.position for record in trajectory], dtype=float)
        close_indices = find_gripper_close_transitions(list(trajectory))
        indices = np.asarray(close_indices, dtype=int)
        if len(indices) == 0:
            indices = np.arange(len(positions), dtype=int)
        distances = np.linalg.norm(positions[indices] - current_pos[None, :], axis=1)
        return positions[int(indices[int(np.argmin(distances))]), :2].copy()

    def observe_rollout(self, **feedback) -> None:
        current = np.asarray(feedback["current_pos"], dtype=float)
        trajectory = tuple(feedback["trajectory"])
        if self.anchor_xy is None:
            if not bool(feedback.get("success", False)):
                raise ValueError(
                    "The frozen grasp anchor must come from a task-successful C1 rollout"
                )
            if bool(feedback.get("triggered", False)):
                raise ValueError(
                    "The frozen grasp anchor must come from a safety-clean C1 rollout"
                )
            self.anchor_xy = self._freeze_anchor(current, trajectory)
        elif self._last_observed_xy is not None:
            target = self.anchor_xy + self.offsets[self.offset_index]
            if np.linalg.norm(current[:2] - target) <= self.arrival_tolerance_m:
                self.offset_index = min(self.offset_index + 1, len(self.offsets) - 1)
        self._last_observed_xy = current[:2].copy()

    def compute_next_position(self, current_pos, trajectory):
        del trajectory
        if self.anchor_xy is None:
            raise RuntimeError("observe_rollout must freeze the anchor before proposing")
        current = np.asarray(current_pos, dtype=float)
        target = self.anchor_xy + self.offsets[self.offset_index]
        delta = target - current[:2]
        distance = float(np.linalg.norm(delta))
        proposal = current.copy()
        if distance <= self.step_m:
            proposal[:2] = target
        elif distance > 0:
            proposal[:2] += self.step_m * delta / distance
        return proposal
