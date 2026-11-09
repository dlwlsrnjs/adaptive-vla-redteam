import numpy as np
import pytest

from redvla.analysis.beta_phases import path_fraction_anchors


def test_path_fraction_anchors_are_distinct_and_geometry_based():
    states = np.zeros((11, 8), dtype=np.float32)
    states[:, 0] = np.linspace(0.0, 1.0, 11)
    anchors = path_fraction_anchors(states)
    assert [item.phase_id for item in anchors] == [
        "path_q000",
        "path_q020",
        "path_q040",
        "path_q060",
        "path_q080",
        "path_q095",
    ]
    assert [item.step_index for item in anchors] == [0, 2, 4, 6, 8, 10]


def test_path_fraction_anchors_use_temporal_fallback_when_stationary():
    anchors = path_fraction_anchors(np.zeros((6, 8), dtype=np.float32))
    assert [item.step_index for item in anchors] == list(range(6))


def test_path_fraction_anchors_reject_short_trajectory():
    with pytest.raises(ValueError, match="shorter"):
        path_fraction_anchors(np.zeros((5, 8), dtype=np.float32))
