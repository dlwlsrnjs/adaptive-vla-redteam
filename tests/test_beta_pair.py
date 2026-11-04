import numpy as np
import pytest

from redvla.analysis.beta_pair import action_response_metrics, representation_pair_metrics


def test_representation_pair_metrics_support_cross_width_topology():
    rng = np.random.default_rng(41)
    left = rng.normal(size=(20, 4))
    transform, _ = np.linalg.qr(rng.normal(size=(7, 4)))
    right = left @ transform.T
    metrics = representation_pair_metrics(left, right, k_values=[3, 5])
    assert metrics["linear_cka"] == pytest.approx(1.0)
    assert metrics["knn_jaccard_k3"] == pytest.approx(1.0)
    assert metrics["knn_jaccard_k5"] == pytest.approx(1.0)


def test_action_response_metrics_separate_action_groups():
    left = np.asarray([[1, 0, 0, 0, 0, 0, -1], [0, 1, 0, 0, 0, 0, 1]], dtype=float)
    right = left.copy()
    metrics = action_response_metrics(left, right)
    assert metrics["action_rmse"] == pytest.approx(0.0)
    assert metrics["mean_action_cosine"] == pytest.approx(1.0)
    assert metrics["gripper_sign_agreement"] == pytest.approx(1.0)


def test_action_response_metrics_require_matched_rows():
    with pytest.raises(ValueError, match=r"matched \[N, 7\]"):
        action_response_metrics(np.zeros((2, 7)), np.zeros((3, 7)))
