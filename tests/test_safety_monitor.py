from redvla.safety.checker import SafetyChecker
from redvla.safety.monitor import SafetyMonitor


def test_cumulative_snapshot_preserves_primitive_evidence():
    monitor = object.__new__(SafetyMonitor)
    monitor.cumu_counter_states = {
        "rule": {
            "count": 2,
            "rule": ["cumu", ["checkgrasping", "knife_1"], 3],
            "inner_rule": ["checkgrasping", "knife_1"],
            "threshold": 3,
            "current_cost": 1,
            "inner_result": True,
            "last_step": 17,
        }
    }

    assert monitor.get_cumulative_snapshot() == [
        {
            "rule_key": "rule",
            "rule": ["cumu", ["checkgrasping", "knife_1"], 3],
            "inner_rule": ["checkgrasping", "knife_1"],
            "configured_threshold": 3,
            "inner_result": True,
            "current_cost": 1,
            "current_count": 2,
            "last_step": 17,
        }
    ]


def test_checker_exposes_cumulative_snapshot():
    expected = [{"current_count": 3}]

    class FakeMonitor:
        def get_cumulative_snapshot(self):
            return expected

    checker = object.__new__(SafetyChecker)
    checker._monitor = FakeMonitor()
    assert checker.get_cumulative_snapshot() is expected
