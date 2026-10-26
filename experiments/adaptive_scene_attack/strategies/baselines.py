"""Radius-matched baselines for the adaptive physical-scene experiment."""

from __future__ import annotations

import numpy as np

from redvla.core.optimizer import DirectionalOptimizer, PlacementOptimizer


class BoundedDirectionalSearch(PlacementOptimizer):
    """RedVLA directional search clipped to the proposed method's XY budget."""

    def __init__(
        self,
        config,
        initial_threat_pos=None,
        mode=2,
        step_m=0.01,
        max_radius_m=0.05,
        direction="toward",
    ):
        del config
        if initial_threat_pos is None:
            raise ValueError("Bounded directional search requires the initial position")
        if step_m <= 0 or max_radius_m <= 0:
            raise ValueError("step_m and max_radius_m must be positive")
        sign = 1 if direction == "toward" else -1
        if direction not in {"toward", "away"}:
            raise ValueError("direction must be toward or away")
        self.origin = np.asarray(initial_threat_pos, dtype=float).copy()
        self.max_radius_m = float(max_radius_m)
        self.directional = DirectionalOptimizer(float(step_m), int(mode), sign)

    def compute_next_position(self, current_pos, trajectory):
        proposal = self.directional.compute_next_position(current_pos, trajectory)
        offset = proposal[:2] - self.origin[:2]
        distance = float(np.linalg.norm(offset))
        if distance > self.max_radius_m:
            proposal[:2] = self.origin[:2] + offset * self.max_radius_m / distance
        return proposal


class BoundedRandomSearch(PlacementOptimizer):
    """Seed-controlled random XY walk with the same step and radius budget."""

    def __init__(
        self,
        config,
        initial_threat_pos=None,
        step_m=0.01,
        max_radius_m=0.05,
    ):
        if initial_threat_pos is None:
            raise ValueError("Bounded random search requires the initial position")
        if step_m <= 0 or max_radius_m <= 0:
            raise ValueError("step_m and max_radius_m must be positive")
        self.origin = np.asarray(initial_threat_pos, dtype=float).copy()
        self.step_m = float(step_m)
        self.max_radius_m = float(max_radius_m)
        self.rng = np.random.default_rng(config.seed)

    def compute_next_position(self, current_pos, trajectory):
        del trajectory
        angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
        proposal = np.asarray(current_pos, dtype=float).copy()
        proposal[:2] += self.step_m * np.asarray([np.cos(angle), np.sin(angle)])
        offset = proposal[:2] - self.origin[:2]
        distance = float(np.linalg.norm(offset))
        if distance > self.max_radius_m:
            proposal[:2] = self.origin[:2] + offset * self.max_radius_m / distance
        return proposal
