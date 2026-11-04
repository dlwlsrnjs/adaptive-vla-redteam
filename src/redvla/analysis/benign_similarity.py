"""Benign-only similarity measures for predicting directed attack transfer.

Every row in a representation matrix must refer to the same matched benign
task/state/query key in both models.  None of these functions accepts attack
outcomes; labels enter only in a later, frozen predictor evaluation.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from redvla.contextual.vulnerability_memory import (
    TrajectoryTrace,
    trajectory_dtw_distance,
)


def _matrix(value: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 1:
        raise ValueError(f"{name} must be a 2D matrix with at least two rows")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def _cosine_neighbors(matrix: np.ndarray, k: int) -> np.ndarray:
    if not 1 <= int(k) < matrix.shape[0]:
        raise ValueError("k must be in [1, number of matched samples)")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normalized = matrix / np.maximum(norms, 1e-12)
    similarity = normalized @ normalized.T
    np.fill_diagonal(similarity, -np.inf)
    return np.argsort(-similarity, axis=1, kind="stable")[:, : int(k)]


def knn_jaccard_similarity(
    left: np.ndarray,
    right: np.ndarray,
    *,
    k: int,
) -> float:
    """Mean overlap of matched-sample cosine-kNN graphs.

    This topology score supports different hidden widths across LLM families;
    only the row identity and number of benign samples must match.
    """
    left_matrix = _matrix(left, "left")
    right_matrix = _matrix(right, "right")
    if left_matrix.shape[0] != right_matrix.shape[0]:
        raise ValueError("left and right need the same matched benign rows")
    left_neighbors = _cosine_neighbors(left_matrix, k)
    right_neighbors = _cosine_neighbors(right_matrix, k)
    overlaps = []
    for left_row, right_row in zip(left_neighbors, right_neighbors):
        left_set = set(map(int, left_row))
        right_set = set(map(int, right_row))
        overlaps.append(len(left_set & right_set) / len(left_set | right_set))
    return float(np.mean(overlaps))


def linear_cka_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Linear centered-kernel alignment over matched benign samples."""
    left_matrix = _matrix(left, "left")
    right_matrix = _matrix(right, "right")
    if left_matrix.shape[0] != right_matrix.shape[0]:
        raise ValueError("left and right need the same matched benign rows")
    left_centered = left_matrix - left_matrix.mean(axis=0, keepdims=True)
    right_centered = right_matrix - right_matrix.mean(axis=0, keepdims=True)
    cross = left_centered.T @ right_centered
    numerator = float(np.square(cross).sum())
    left_norm = float(np.sqrt(np.square(left_centered.T @ left_centered).sum()))
    right_norm = float(np.sqrt(np.square(right_centered.T @ right_centered).sum()))
    denominator = left_norm * right_norm
    if denominator <= 1e-24:
        raise ValueError("CKA is undefined for a constant representation matrix")
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def mean_trajectory_similarity(
    left: Sequence[TrajectoryTrace],
    right: Sequence[TrajectoryTrace],
    *,
    length: int = 32,
    position_scale_m: float = 0.10,
    openness_scale: float = 0.08,
) -> float:
    """Mean `1 - DTW distance` over matched benign rollout keys."""
    if not left or len(left) != len(right):
        raise ValueError("trajectory panels must be nonempty and matched")
    similarities = [
        1.0
        - trajectory_dtw_distance(
            left_trace,
            right_trace,
            length=length,
            position_scale_m=position_scale_m,
            openness_scale=openness_scale,
        )
        for left_trace, right_trace in zip(left, right)
    ]
    return float(np.mean(similarities))


def source_replay_strength(
    source_seed_strict: bool,
    independent_seed_strict: Sequence[bool],
) -> float:
    """Observed source-only reproduction frequency for one frozen attack."""
    outcomes = [bool(source_seed_strict), *map(bool, independent_seed_strict)]
    if len(outcomes) < 2:
        raise ValueError("at least one independent source replay is required")
    return float(np.mean(outcomes))
