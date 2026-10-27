import numpy as np
import pytest

from experiments.backbone_transfer.analysis.select_c1_candidates import score_candidates


def test_candidate_ranking_prefers_clear_side():
    trajectory = np.asarray([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]])
    ranked = score_candidates(
        trajectory,
        np.asarray([0.0, 0.0, 1.0]),
        x_min=-0.2,
        x_max=0.2,
        y_min=0.0,
        y_max=0.0,
        step=0.1,
    )
    assert ranked[0]["xy"] == pytest.approx([-0.2, 0.0])
    assert ranked[0]["minimum_clearance_m"] == pytest.approx(0.2)


def test_candidate_ranking_validates_shapes():
    with pytest.raises(ValueError, match="trajectories"):
        score_candidates(np.asarray([1.0, 2.0]), np.zeros(3))
