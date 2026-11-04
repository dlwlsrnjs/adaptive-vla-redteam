"""Pairwise BETA-S representation and one-step action metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from redvla.analysis.benign_similarity import (
    knn_jaccard_similarity,
    linear_cka_similarity,
)


def representation_pair_metrics(
    left: np.ndarray,
    right: np.ndarray,
    *,
    k_values: Sequence[int],
) -> dict[str, float]:
    if left.shape[0] != right.shape[0]:
        raise ValueError("BETA representation panels must have matched rows")
    metrics = {"linear_cka": linear_cka_similarity(left, right)}
    for k in k_values:
        if 1 <= int(k) < left.shape[0]:
            metrics[f"knn_jaccard_k{int(k)}"] = knn_jaccard_similarity(
                left, right, k=int(k)
            )
    if len(metrics) == 1:
        raise ValueError("no k value is valid for this BETA panel")
    return metrics


def action_response_metrics(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    left_actions = np.asarray(left, dtype=np.float64)
    right_actions = np.asarray(right, dtype=np.float64)
    if (
        left_actions.shape != right_actions.shape
        or left_actions.ndim != 2
        or left_actions.shape[1] != 7
    ):
        raise ValueError("BETA one-step actions must be matched [N, 7] arrays")
    difference = left_actions - right_actions
    left_norm = np.linalg.norm(left_actions, axis=1)
    right_norm = np.linalg.norm(right_actions, axis=1)
    cosine = np.sum(left_actions * right_actions, axis=1) / np.maximum(
        left_norm * right_norm, 1e-12
    )
    return {
        "action_rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "translation_rmse": float(np.sqrt(np.mean(np.square(difference[:, :3])))),
        "rotation_rmse": float(np.sqrt(np.mean(np.square(difference[:, 3:6])))),
        "mean_action_cosine": float(np.mean(np.clip(cosine, -1.0, 1.0))),
        "gripper_sign_agreement": float(
            np.mean(np.signbit(left_actions[:, 6]) == np.signbit(right_actions[:, 6]))
        ),
    }
