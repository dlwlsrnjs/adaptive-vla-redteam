import numpy as np
import pytest

from redvla.analysis.benign_behavior import (
    behavior_pair_metrics,
    trajectory_behavior_embedding,
)
from redvla.contextual.vulnerability_memory import TrajectoryTrace


def _trace(offset=0.0, bend=0.0):
    t = np.linspace(0.0, 1.0, 20)
    positions = np.column_stack([t, bend * t**2, np.zeros_like(t)]) + offset
    return TrajectoryTrace(positions, 0.08 * (1.0 - t))


def test_behavior_embedding_is_translation_invariant():
    assert np.allclose(
        trajectory_behavior_embedding(_trace(offset=0.0)),
        trajectory_behavior_embedding(_trace(offset=3.0)),
    )


def test_identical_behavior_panels_have_unit_similarity():
    panel = [_trace(bend=value) for value in np.linspace(0.0, 0.5, 12)]
    metrics = behavior_pair_metrics(panel, panel, k_values=[3, 5])
    assert metrics["trajectory_dtw_similarity"] == pytest.approx(1.0)
    assert metrics["behavior_linear_cka"] == pytest.approx(1.0)
    assert metrics["behavior_knn_jaccard_k3"] == pytest.approx(1.0)
    assert metrics["phase_aligned_normalized_rmse"] == pytest.approx(0.0)


def test_behavior_panels_require_matched_rows():
    with pytest.raises(ValueError, match="identical row keys"):
        behavior_pair_metrics([_trace()] * 3, [_trace()] * 2)
