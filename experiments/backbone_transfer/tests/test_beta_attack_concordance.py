import numpy as np

from experiments.backbone_transfer.analysis.analyze_beta_attack_concordance import (
    _bh_adjust,
    exact_qap,
    exact_vector_permutation,
)


def test_exact_qap_detects_identical_three_model_geometry():
    matrix = np.asarray(
        [
            [1.0, 0.9, 0.1],
            [0.9, 1.0, 0.4],
            [0.1, 0.4, 1.0],
        ]
    )
    result = exact_qap(matrix, matrix)
    assert result["rho"] == 1.0
    assert result["permutations"] == 6
    assert 0.0 < result["p_qap_one_sided"] <= 1.0


def test_exact_qap_supports_partial_rank_control():
    predictor = np.asarray(
        [[1.0, 0.8, 0.2], [0.8, 1.0, 0.5], [0.2, 0.5, 1.0]]
    )
    outcome = np.asarray(
        [[1.0, 0.7, 0.3], [0.7, 1.0, 0.4], [0.3, 0.4, 1.0]]
    )
    control = np.asarray(
        [[1.0, 0.2, 0.6], [0.2, 1.0, 0.9], [0.6, 0.9, 1.0]]
    )
    result = exact_qap(predictor, outcome, control=control)
    assert np.isfinite(result["rho"])
    assert result["permutations"] == 6


def test_bh_adjustment_is_monotonic_in_sorted_p_values():
    p_values = [0.01, 0.04, 0.03, 0.2]
    adjusted = _bh_adjust(p_values)
    ordered = sorted(zip(p_values, adjusted))
    assert all(left[1] <= right[1] for left, right in zip(ordered, ordered[1:]))
    assert all(p <= q <= 1.0 for p, q in zip(p_values, adjusted))


def test_exact_vector_permutation_enumerates_all_labels():
    predictor = np.asarray([0.1, 0.4, 0.9])
    outcome = np.asarray([0.2, 0.5, 0.8])
    result = exact_vector_permutation(predictor, outcome)
    assert result["rho"] == 1.0
    assert result["permutations"] == 6
