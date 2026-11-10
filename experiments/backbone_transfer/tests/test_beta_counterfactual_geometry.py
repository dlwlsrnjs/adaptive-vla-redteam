import numpy as np

from experiments.backbone_transfer.analysis.analyze_beta_counterfactual_geometry import (
    _fingerprints,
)
from experiments.backbone_transfer.evaluation.run_beta_counterfactual_probe import VARIANTS


def test_fingerprint_uses_paired_complete_action_paths():
    actions = np.zeros((2, len(VARIANTS), 3, 7), dtype=np.float32)
    lengths = np.full((2, len(VARIANTS)), 3, dtype=np.int32)
    actions[0, 1, :, 0] = 1.0
    actions[1, 1, :, 1] = 1.0
    result = _fingerprints(actions, lengths, points=4)
    assert result.shape == (2, 3 * 4 * 6)
    assert not np.allclose(result[0], result[1])
