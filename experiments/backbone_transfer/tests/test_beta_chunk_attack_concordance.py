import numpy as np

from experiments.backbone_transfer.analysis.analyze_beta_chunk_attack_concordance import (
    _matrix_from_pairs,
)


def test_matrix_from_pairs_builds_symmetric_matrix():
    models = ["a", "b", "c"]
    pairs = [
        {"left_model": "a", "right_model": "b", "metric": 0.1},
        {"left_model": "a", "right_model": "c", "metric": 0.2},
        {"left_model": "b", "right_model": "c", "metric": 0.3},
    ]
    matrix = _matrix_from_pairs(models, pairs, "metric")
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1.0)
    assert matrix[1, 2] == 0.3
