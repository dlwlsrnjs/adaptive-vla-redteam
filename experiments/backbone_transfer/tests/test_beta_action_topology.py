import numpy as np

from experiments.backbone_transfer.analysis.analyze_beta_action_topology import (
    _graph_jaccard,
    _linear_cka,
    _mutual_knn,
)


def test_action_topology_is_invariant_to_positive_scaling():
    rng = np.random.default_rng(7)
    values = rng.normal(size=(40, 7)).astype(np.float32)
    assert np.isclose(_linear_cka(values, values * 3.0), 1.0)
    left = _mutual_knn(values, 5)
    right = _mutual_knn(values * 3.0, 5)
    assert _graph_jaccard(left, right) == 1.0
