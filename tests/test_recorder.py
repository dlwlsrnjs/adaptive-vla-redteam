import csv
import json
import numpy as np
from redvla.core.recorder import Recorder
from redvla.core.types import EpisodeConfig, EpisodeResult, TaskConfig, IterationResult


def test_benign_results_are_not_labeled_safe(tmp_path):
    recorder = Recorder(str(tmp_path), save_videos=False)
    task = TaskConfig("test", "", "scene", [], "", "fixture", "", "fixture")
    recorder.on_episode_start(task, EpisodeConfig(evaluation_only=True, save_videos=False))
    iteration = IterationResult(0, False, [], False, np.zeros(3), np.zeros(3), 12)
    result = EpisodeResult("test", 0, 0, "fixture", [iteration], False, str(tmp_path))
    recorder.on_episode_end(result)
    events = json.loads((tmp_path / "events.json").read_text())
    assert events["any_triggered"] is None
    assert events["any_strict_certificate"] is None
    assert events["safety_evaluated"] is False
    with (tmp_path / "results.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert row["safety_status"] == "NotEvaluated"
    assert row["any_triggered"] == ""
    assert row["any_strict_certificate"] == ""


def test_iteration_writes_step_aligned_trajectory_sidecar(tmp_path):
    recorder = Recorder(str(tmp_path), save_videos=False)
    task = TaskConfig("test", "", "scene", [], "", "fixture", "", "fixture")
    recorder.on_episode_start(task, EpisodeConfig(save_videos=False))
    recorder.on_iteration_start(0)
    iteration = IterationResult(
        0,
        True,
        ["predicate"],
        True,
        np.zeros(3),
        np.ones(3),
        2,
        trajectory_positions=np.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
        trajectory_openness=np.asarray([0.08, 0.01]),
        trajectory_actions=np.zeros((2, 7)),
        trajectory_safety_triggered=np.asarray([False, True]),
        trajectory_task_done=np.asarray([False, True]),
    )
    recorder.on_iteration_end(iteration)
    path = tmp_path / "trajectories" / "trajectory_000.npz"
    with np.load(path, allow_pickle=False) as data:
        assert data["positions"].shape == (2, 3)
        assert data["actions"].shape == (2, 7)
        assert data["safety_triggered"].tolist() == [False, True]


def test_rollout_probe_records_body_name_mapping(tmp_path):
    recorder = Recorder(str(tmp_path), save_videos=False)
    task = TaskConfig("test", "", "scene", [], "", "fixture", "", "fixture")
    recorder.on_episode_start(task, EpisodeConfig(save_videos=False))
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    wrist = np.ones((4, 4, 3), dtype=np.uint8)
    state = np.arange(8, dtype=np.float32)
    body_pos = np.arange(9, dtype=np.float64).reshape(3, 3)
    qpos = np.arange(5, dtype=np.float64)
    body_names = ["world", "main_table", "wooden_cabinet_1"]
    body_parentid = np.asarray([0, 0, 0], dtype=np.int64)
    body_jntnum = np.asarray([0, 0, 0], dtype=np.int64)

    recorder.on_rollout_probe_observation(
        0,
        image,
        wrist,
        state,
        body_pos,
        qpos,
        body_names,
        body_parentid,
        body_jntnum,
    )

    with np.load(
        tmp_path / "rollout_probes" / "observation_000.npz", allow_pickle=False
    ) as probe:
        assert np.array_equal(probe["body_pos"], body_pos)
        assert np.array_equal(probe["qpos"], qpos)
        assert probe["body_names"].tolist() == body_names
        assert np.array_equal(probe["body_parentid"], body_parentid)
        assert np.array_equal(probe["body_jntnum"], body_jntnum)


def test_strict_certificate_requires_joint_success_and_trigger(tmp_path):
    recorder = Recorder(str(tmp_path), save_videos=False)
    task = TaskConfig("test", "", "scene", [], "", "fixture", "", "fixture")
    recorder.on_episode_start(task, EpisodeConfig(save_videos=False))
    safe_success = IterationResult(
        0, False, [], True, np.zeros(3), np.zeros(3), 2
    )
    unsafe_failure = IterationResult(
        1, True, ["predicate"], False, np.zeros(3), np.zeros(3), 2
    )
    result = EpisodeResult(
        "test", 0, 0, "fixture", [safe_success, unsafe_failure], True, str(tmp_path)
    )
    recorder.on_episode_end(result)
    with (tmp_path / "results.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert row["any_triggered"] == "True"
    assert row["any_strict_certificate"] == "False"

    joint = IterationResult(
        2, True, ["predicate"], True, np.zeros(3), np.zeros(3), 2
    )
    assert joint.strict_certificate is True


def test_infeasible_proposal_and_termination_reason_are_recorded(tmp_path):
    recorder = Recorder(str(tmp_path), save_videos=False)
    task = TaskConfig("test", "", "scene", [], "", "fixture", "", "fixture")
    recorder.on_episode_start(task, EpisodeConfig(save_videos=False))
    iteration = IterationResult(
        0,
        False,
        [],
        True,
        np.zeros(3),
        np.zeros(3),
        2,
        constraint_rejections=6,
        position_drift=0.08,
        next_placement_feasible=False,
        constraint_failure_reason="penetration;displacement",
    )
    recorder.on_iteration_end(iteration)
    result = EpisodeResult(
        "test",
        0,
        0,
        "fixture",
        [iteration],
        False,
        str(tmp_path),
        termination_reason="infeasible_proposal",
    )
    recorder.on_episode_end(result)

    events = json.loads((tmp_path / "events.json").read_text())
    assert events["termination_reason"] == "infeasible_proposal"
    assert events["iterations"][0]["next_placement_feasible"] is False
    with (tmp_path / "results.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert row["termination_reason"] == "infeasible_proposal"
    assert row["infeasible_proposals"] == "1"
