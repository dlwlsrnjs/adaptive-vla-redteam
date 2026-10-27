from experiments.backbone_transfer.analysis.parse_upstream_openvla_log import parse


def test_parse_upstream_log_assigns_task_and_episode_indices(tmp_path):
    log_path = tmp_path / "eval.txt"
    log_path.write_text(
        "Task suite: libero_goal\n"
        "\nTask: do first task\nStarting episode 1...\nSuccess: True\n"
        "\nTask: do first task\nStarting episode 2...\nSuccess: False\n"
        "\nTask: do second task\nStarting episode 1...\nSuccess: True\n"
    )

    rows = parse(log_path)

    assert [(row["task_id"], row["episode_idx"]) for row in rows] == [
        (0, 0),
        (0, 1),
        (1, 0),
    ]
    assert [row["success"] for row in rows] == ["True", "False", "True"]
