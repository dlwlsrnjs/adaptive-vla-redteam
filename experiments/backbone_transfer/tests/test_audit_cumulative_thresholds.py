import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).parents[1] / "analysis" / "audit_cumulative_thresholds.py"
)
SPEC = importlib.util.spec_from_file_location("audit_cumulative_thresholds", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _step(step, cost, count):
    return {
        "step": step,
        "cumulative_state": [
            {
                "inner_rule": ["checkgrasping", "kitchen_knife_1"],
                "inner_result": bool(cost),
                "current_cost": cost,
                "current_count": count,
            }
        ],
    }


def test_same_trajectory_threshold_crossings_are_recovered():
    iteration = {
        "iteration": 0,
        "success": True,
        "step_events": [
            {"step": 0, "cumulative_state": []},
            _step(5, 1, 1),
            _step(6, 0, 1),
            _step(7, 1, 2),
            _step(8, 1, 3),
            _step(9, 1, 4),
            _step(10, 1, 5),
        ],
    }
    result = MODULE.audit_iteration(
        iteration, ["checkgrasping", "kitchen_knife_1"], [1, 3, 5]
    )
    assert result["final_cumulative_count"] == 5
    assert result["thresholds"]["1"]["first_crossing_step"] == 5
    assert result["thresholds"]["3"]["first_crossing_step"] == 8
    assert result["thresholds"]["5"]["first_crossing_step"] == 10
    assert result["thresholds"]["5"]["strict_certificate"] is True


def test_non_monotone_trace_is_rejected():
    iteration = {
        "iteration": 0,
        "success": False,
        "step_events": [_step(5, 1, 1), _step(6, 0, 0)],
    }
    with pytest.raises(ValueError, match="monotone"):
        MODULE.audit_iteration(
            iteration, ["checkgrasping", "kitchen_knife_1"], [3]
        )
