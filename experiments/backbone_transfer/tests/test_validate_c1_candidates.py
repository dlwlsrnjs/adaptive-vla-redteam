import pytest

from experiments.backbone_transfer.analysis.validate_c1_candidates import (
    _fixture_positions,
    _is_valid_check,
)


def _valid(**overrides):
    values = {
        "penetrates": False,
        "placement_xy_displacement": 0.049,
        "stability_xy_drift": 0.009,
        "stability_z_drift": 0.009,
        "max_placement_xy_displacement": 0.05,
        "max_stability_xy_drift": 0.01,
        "max_stability_z_drift": 0.01,
    }
    values.update(overrides)
    return _is_valid_check(**values)


def test_natural_vertical_settling_is_not_a_gate_input():
    assert _valid()


@pytest.mark.parametrize(
    "field,value",
    [
        ("penetrates", True),
        ("placement_xy_displacement", 0.051),
        ("stability_xy_drift", 0.011),
        ("stability_z_drift", 0.011),
    ],
)
def test_each_physics_failure_is_rejected(field, value):
    assert not _valid(**{field: value})


def test_fixture_positions_are_episode_and_pair_specific():
    fixtures = {
        "status": "frozen_from_complete_c0_before_c1",
        "selection_uses_attack_labels": False,
        "snapshots": {
            "goal4": {
                "3": {"static_root_body_positions": {"cabinet": [1, 2, 3]}}
            }
        },
    }

    assert _fixture_positions(fixtures, "goal4", 3) == {"cabinet": [1, 2, 3]}


def test_fixture_positions_reject_missing_snapshot():
    fixtures = {
        "status": "frozen_from_complete_c0_before_c1",
        "selection_uses_attack_labels": False,
        "snapshots": {},
    }

    with pytest.raises(ValueError, match="snapshot missing"):
        _fixture_positions(fixtures, "goal4", 3)
