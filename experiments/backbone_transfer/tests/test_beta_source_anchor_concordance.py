import numpy as np

from experiments.backbone_transfer.analysis.analyze_beta_attack_concordance import (
    exact_vector_permutation,
)


def test_directed_source_target_permutation_can_control_task_capability():
    predictor = np.asarray([0.1, 0.4, 0.3, 0.9])
    attack = np.asarray([0.2, 0.5, 0.4, 0.8])
    task = np.asarray([0.9, 0.1, 0.4, 0.5])
    result = exact_vector_permutation(predictor, attack, control=task)
    assert np.isfinite(result["rho"])
    assert result["permutations"] == 24
