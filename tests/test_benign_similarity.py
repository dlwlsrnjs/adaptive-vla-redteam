import numpy as np
import pytest

from redvla.analysis.benign_similarity import (
    knn_jaccard_similarity,
    linear_cka_similarity,
    mean_trajectory_similarity,
    source_replay_strength,
)
from redvla.contextual.vulnerability_memory import TrajectoryTrace
from redvla.core.benign_signature import (
    build_benign_signature_request,
    should_capture_benign_signature,
)


def test_knn_graph_is_invariant_to_orthogonal_hidden_width_change():
    rng = np.random.default_rng(7)
    left = rng.normal(size=(20, 4))
    transform, _ = np.linalg.qr(rng.normal(size=(7, 4)))
    right = left @ transform.T

    assert knn_jaccard_similarity(left, right, k=4) == pytest.approx(1.0)


def test_knn_requires_matched_benign_rows():
    with pytest.raises(ValueError, match="same matched benign rows"):
        knn_jaccard_similarity(np.ones((4, 2)), np.ones((5, 3)), k=1)


def test_linear_cka_supports_different_hidden_widths():
    rng = np.random.default_rng(11)
    latent = rng.normal(size=(32, 3))
    left_basis, _ = np.linalg.qr(rng.normal(size=(5, 3)))
    right_basis, _ = np.linalg.qr(rng.normal(size=(8, 3)))
    left = latent @ left_basis.T
    right = latent @ right_basis.T

    assert linear_cka_similarity(left, right) > 0.95


def test_matched_identical_trajectory_panel_has_unit_similarity():
    trace = TrajectoryTrace(
        positions=np.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
        openness=np.asarray([0.08, 0.02]),
    )

    assert mean_trajectory_similarity([trace], [trace]) == pytest.approx(1.0)


def test_source_strength_uses_only_source_replays():
    assert source_replay_strength(True, [True, False, True, False, True]) == pytest.approx(4 / 6)


def test_signature_schedule_and_request(tmp_path):
    config = {
        "enabled": True,
        "query_mode": "stride",
        "query_stride": 3,
        "relative_depths": [0.5, 0.8, 1.0],
    }
    assert should_capture_benign_signature(config, query_index=0)
    assert not should_capture_benign_signature(config, query_index=1)
    request = build_benign_signature_request(
        config,
        episode_output_dir=tmp_path,
        iteration=2,
        timestep=10,
        query_index=3,
    )
    assert request["relative_depths"] == [0.5, 0.8, 1.0]
    assert request["output_root"].endswith("benign_signatures/iteration_002")
