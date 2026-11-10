import numpy as np

from experiments.backbone_transfer.analysis.analyze_beta_chunk_geometry import (
    _chunk_embeddings,
    _resample,
    _residualize,
)


def test_resample_preserves_constant_sequence():
    sequence = np.repeat(np.arange(7, dtype=np.float64)[None, :], 3, axis=0)
    result = _resample(sequence, 11)
    assert result.shape == (11, 7)
    assert np.allclose(result, sequence[0])


def test_chunk_motion_uses_complete_chunk_not_only_first_action():
    actions = np.zeros((2, 3, 7), dtype=np.float32)
    actions[:, 0, 0] = 1.0
    actions[0, 1:, 1] = 1.0
    actions[1, 1:, 2] = 1.0
    embeddings = _chunk_embeddings(actions, np.asarray([3, 3]), points=5)
    assert np.allclose(actions[0, 0], actions[1, 0])
    assert not np.allclose(embeddings["chunk_motion6"][0], embeddings["chunk_motion6"][1])


def test_task_phase_residualization_removes_group_means():
    values = np.asarray([[1.0], [3.0], [10.0], [14.0]])
    groups = [("task0", "q000"), ("task0", "q000"), ("task1", "q040"), ("task1", "q040")]
    residual = _residualize(values, groups)
    assert np.allclose(residual[:2].mean(axis=0), 0.0)
    assert np.allclose(residual[2:].mean(axis=0), 0.0)
