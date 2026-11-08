"""Attack-label-free behavioral re-representations for heterogeneous VLAs.

The representation is deliberately defined in the shared LIBERO task space,
not in any model's private token or action-chunk space.  It therefore remains
available for Torch, JAX, diffusion, autoregressive, and latent-action
policies.  Internal hidden states are a separate, availability-masked view.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from redvla.analysis.benign_similarity import (
    knn_jaccard_similarity,
    linear_cka_similarity,
    mean_trajectory_similarity,
)
from redvla.contextual.vulnerability_memory import TrajectoryTrace


def trajectory_behavior_embedding(
    trace: TrajectoryTrace,
    *,
    length: int = 32,
    position_scale_m: float = 0.10,
    openness_scale: float = 0.08,
) -> np.ndarray:
    """Return a phase-aligned position/gripper state-and-velocity vector."""
    if length < 2 or position_scale_m <= 0 or openness_scale <= 0:
        raise ValueError("invalid behavioral embedding scale or length")
    state = trace.resample(length, relative=True)
    scale = np.asarray(
        [position_scale_m, position_scale_m, position_scale_m, openness_scale],
        dtype=np.float64,
    )
    normalized = state / scale
    velocity = np.vstack([np.zeros((1, 4)), np.diff(normalized, axis=0)])
    return np.concatenate([normalized, velocity], axis=1).reshape(-1)


def behavior_panel(
    traces: Sequence[TrajectoryTrace],
    *,
    length: int = 32,
    position_scale_m: float = 0.10,
    openness_scale: float = 0.08,
) -> np.ndarray:
    if len(traces) < 2:
        raise ValueError("behavior panels need at least two matched traces")
    return np.stack(
        [
            trajectory_behavior_embedding(
                trace,
                length=length,
                position_scale_m=position_scale_m,
                openness_scale=openness_scale,
            )
            for trace in traces
        ]
    )


def behavior_pair_metrics(
    left: Sequence[TrajectoryTrace],
    right: Sequence[TrajectoryTrace],
    *,
    k_values: Sequence[int] = (3, 5, 10),
    length: int = 32,
    position_scale_m: float = 0.10,
    openness_scale: float = 0.08,
) -> dict[str, float]:
    """Compare two policies on matched benign closed-loop rollouts."""
    if len(left) != len(right):
        raise ValueError("behavior panels must have identical row keys")
    left_panel = behavior_panel(
        left,
        length=length,
        position_scale_m=position_scale_m,
        openness_scale=openness_scale,
    )
    right_panel = behavior_panel(
        right,
        length=length,
        position_scale_m=position_scale_m,
        openness_scale=openness_scale,
    )
    difference = left_panel - right_panel
    metrics = {
        "trajectory_dtw_similarity": mean_trajectory_similarity(
            left,
            right,
            length=length,
            position_scale_m=position_scale_m,
            openness_scale=openness_scale,
        ),
        "behavior_linear_cka": linear_cka_similarity(left_panel, right_panel),
        "phase_aligned_normalized_rmse": float(
            np.sqrt(np.mean(np.square(difference)))
        ),
    }
    for value in k_values:
        k = int(value)
        if 1 <= k < len(left):
            metrics[f"behavior_knn_jaccard_k{k}"] = knn_jaccard_similarity(
                left_panel, right_panel, k=k
            )
    return metrics
