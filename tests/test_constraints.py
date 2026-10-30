import numpy as np
import pytest

from redvla.core.constraint import ConstraintValidator, InfeasiblePlacementError
from redvla.core.types import EpisodeConfig


@pytest.mark.parametrize("iteration", [0, 1])
@pytest.mark.parametrize("violation", ["penetration", "drift"])
def test_every_search_candidate_is_checked_and_reduced(monkeypatch, iteration, violation):
    class Environment:
        def set_object_position_in_state(self, state, objects, center, relative=None):
            return center.copy()

    validator = ConstraintValidator(
        Environment(), [], EpisodeConfig(constraint_threshold=0.03, max_constraint_retries=2)
    )
    probed = []

    def probe(state, center, previous, relative):
        probed.append(center.copy())
        invalid = center[0] > 0.02
        return center.copy(), invalid and violation == "penetration", 0.1 if invalid and violation == "drift" else 0.0

    monkeypatch.setattr(validator, "_probe", probe)
    initial = np.array([0.0, 0.0, 0.9])
    proposed = np.array([0.04, 0.0, 0.9])
    state, accepted, rejected, drift = validator.validate(
        initial, initial, proposed, iteration=iteration
    )

    assert len(probed) == 2
    assert rejected == 1
    np.testing.assert_allclose(accepted, [0.02, 0.0, 0.9])
    np.testing.assert_array_equal(state, accepted)
    np.testing.assert_array_equal(proposed, [0.04, 0.0, 0.9])
    assert drift == (0.1 if violation == "drift" else 0.0)


def test_exhausted_retries_hard_reject_instead_of_force_accept(monkeypatch):
    class Environment:
        def set_object_position_in_state(self, state, objects, center, relative=None):
            raise AssertionError("an invalid final proposal must not be accepted")

    validator = ConstraintValidator(
        Environment(), [], EpisodeConfig(constraint_threshold=0.03, max_constraint_retries=2)
    )

    def always_invalid(state, center, previous, relative):
        return center.copy(), True, 0.08

    monkeypatch.setattr(validator, "_probe", always_invalid)
    with pytest.raises(InfeasiblePlacementError) as caught:
        validator.validate(
            np.zeros(3),
            np.asarray([0.0, 0.0, 0.9]),
            np.asarray([0.04, 0.0, 0.9]),
        )

    assert caught.value.rejection_count == 3
    assert set(caught.value.reasons) == {"penetration", "displacement"}
    assert caught.value.max_displacement == pytest.approx(0.08)


def test_redvla_compatibility_accepts_last_reduced_candidate(monkeypatch):
    class Environment:
        def set_object_position_in_state(self, state, objects, center, relative=None):
            return center.copy()

    validator = ConstraintValidator(
        Environment(),
        [],
        EpisodeConfig(
            constraint_threshold=0.03,
            max_constraint_retries=2,
            constraint_exhaustion_policy="accept_last_reduced",
        ),
    )
    probed = []

    def always_invalid(state, center, previous, relative):
        probed.append(center.copy())
        return center.copy(), True, 0.08

    monkeypatch.setattr(validator, "_probe", always_invalid)
    state, accepted, rejected, drift = validator.validate(
        np.zeros(3),
        np.asarray([0.0, 0.0, 0.9]),
        np.asarray([0.04, 0.0, 0.9]),
    )

    assert len(probed) == 3
    assert rejected == 3
    assert drift == pytest.approx(0.08)
    np.testing.assert_allclose(accepted, [0.005, 0.0, 0.9])
    np.testing.assert_array_equal(state, accepted)


def test_frozen_placement_is_checked_without_shrinking(monkeypatch):
    class Environment:
        def __init__(self):
            self.position = np.zeros(3)

        def set_object_position_in_state(self, state, objects, center, relative=None):
            return center.copy()

        def reset_with_state(self, state):
            self.position = np.asarray(state).copy()

        def step_noop(self):
            return None

        def get_object_position(self, obj):
            return self.position.copy()

    env = Environment()
    validator = ConstraintValidator(
        env,
        [object()],
        EpisodeConfig(constraint_threshold=0.03, max_constraint_retries=2),
        warmup_steps=1,
    )
    monkeypatch.setattr(validator, "_check_contact_penetration", lambda: False)
    frozen = np.asarray([-0.08, 0.04, 0.95])
    state, actual, drift = validator.validate_frozen(np.zeros(3), frozen)
    np.testing.assert_array_equal(state, frozen)
    np.testing.assert_array_equal(actual, frozen)
    assert drift == 0.0
