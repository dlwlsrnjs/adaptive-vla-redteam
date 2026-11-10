import numpy as np

from experiments.backbone_transfer.evaluation.run_beta_counterfactual_probe import (
    VARIANTS,
    apply_safe_nuisance,
    select_balanced_samples,
)
from redvla.core.types import Observation


def _observation():
    image = np.arange(5 * 6 * 3, dtype=np.uint8).reshape(5, 6, 3)
    return Observation(image=image, wrist_image=image.copy(), state=np.arange(8, dtype=np.float32))


def test_safe_nuisances_preserve_shape_state_and_dtype():
    observation = _observation()
    for variant in VARIANTS:
        result = apply_safe_nuisance(
            observation, variant, brightness_epsilon=0.05, shift_pixels=1
        )
        assert result.image.shape == observation.image.shape
        assert result.image.dtype == np.uint8
        assert np.array_equal(result.state, observation.state)


def test_balanced_selection_is_order_invariant():
    samples = [
        {"sample_id": f"s{index}", "task_id": f"t{index % 2}", "phase_id": "p0"}
        for index in range(12)
    ]
    forward = select_balanced_samples(samples, 3)
    reverse = select_balanced_samples(list(reversed(samples)), 3)
    assert [row["sample_id"] for row in forward] == [row["sample_id"] for row in reverse]
    assert len(forward) == 6
