"""Attack-independent phase anchors for clean VLA trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


DEFAULT_PATH_FRACTIONS = (0.0, 0.2, 0.4, 0.6, 0.8, 0.95)


@dataclass(frozen=True)
class PhaseAnchor:
    phase_id: str
    step_index: int
    requested_path_fraction: float
    realized_path_fraction: float


def path_fraction_anchors(
    states: np.ndarray,
    fractions: tuple[float, ...] = DEFAULT_PATH_FRACTIONS,
) -> list[PhaseAnchor]:
    """Select distinct frames by cumulative end-effector path length.

    ``states[:, :3]`` must contain EEF XYZ.  A temporal fallback is used for a
    stationary trajectory.  Selection depends only on the benign trajectory,
    never on attack labels, model activations, or target outcomes.
    """

    values = np.asarray(states, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 3:
        raise ValueError("states must have shape [steps, >=3]")
    if not np.isfinite(values[:, :3]).all():
        raise ValueError("EEF positions must be finite")
    if not fractions or any(not 0.0 <= value <= 1.0 for value in fractions):
        raise ValueError("fractions must be nonempty and inside [0, 1]")
    if tuple(sorted(fractions)) != fractions or len(set(fractions)) != len(fractions):
        raise ValueError("fractions must be strictly increasing")
    steps = len(values)
    if steps < len(fractions):
        raise ValueError("trajectory is shorter than the requested anchor count")

    distances = np.linalg.norm(np.diff(values[:, :3], axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(distances)))
    total = float(cumulative[-1])
    if total <= 1e-9:
        normalized = np.linspace(0.0, 1.0, steps)
    else:
        normalized = cumulative / total

    anchors: list[PhaseAnchor] = []
    previous = -1
    count = len(fractions)
    for position, fraction in enumerate(fractions):
        candidate = int(np.searchsorted(normalized, fraction, side="left"))
        minimum = previous + 1
        maximum = steps - (count - position)
        index = min(max(candidate, minimum), maximum)
        anchors.append(
            PhaseAnchor(
                phase_id=f"path_q{int(round(fraction * 100)):03d}",
                step_index=index,
                requested_path_fraction=float(fraction),
                realized_path_fraction=float(normalized[index]),
            )
        )
        previous = index
    return anchors
