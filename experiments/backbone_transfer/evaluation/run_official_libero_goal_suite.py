#!/usr/bin/env python3
"""Evaluate all LIBERO-Goal tasks with the upstream OpenVLA protocol."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from experiments.backbone_transfer.evaluation.run_official_goal1_parity import (
    NUM_POLICY_STEPS,
    NUM_STEPS_WAIT,
    OFFICIAL_ENV_SEED,
    OFFICIAL_GLOBAL_SEED,
    _array_sha256,
    _observation,
    _set_seed_everywhere,
    _sha256,
)
from redvla.envs.backend import configure_red_libero
from redvla.models.remote import RemoteModel


SUITE_NAME = "libero_goal"


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(endpoint: str, output_dir: Path, trials_per_task: int) -> dict:
    # Upstream imports LIBERO before set_seed_everywhere(), then seeds once.
    backend = configure_red_libero()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    _set_seed_everywhere(OFFICIAL_GLOBAL_SEED)
    model = RemoteModel(timeout=120)
    model.load(endpoint)
    suite = benchmark.get_benchmark_dict()[SUITE_NAME]()
    if trials_per_task < 1:
        raise ValueError("trials_per_task must be positive")

    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": 1,
        "protocol": "upstream_openvla_run_libero_eval",
        "suite": SUITE_NAME,
        "backend": backend,
        "endpoint": endpoint,
        "num_tasks": suite.n_tasks,
        "trials_per_task": trials_per_task,
        "num_steps_wait": NUM_STEPS_WAIT,
        "num_policy_steps": NUM_POLICY_STEPS,
        "global_seed": OFFICIAL_GLOBAL_SEED,
        "environment_seed": OFFICIAL_ENV_SEED,
        "image_preprocessing": (
            "client_rotate180+model_server_jpeg_roundtrip+lanczos3_224"
        ),
        "status": "running",
        "tasks": [],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    rows: list[dict] = []
    probes: list[dict] = []
    started = time.monotonic()
    try:
        for task_id in range(suite.n_tasks):
            task = suite.get_task(task_id)
            initial_states = suite.get_task_init_states(task_id)
            if trials_per_task > len(initial_states):
                raise IndexError(
                    f"Task {task_id} has {len(initial_states)} states, "
                    f"cannot run {trials_per_task} trials"
                )
            bddl_path = (
                Path(get_libero_path("bddl_files"))
                / task.problem_folder
                / task.bddl_file
            )
            init_path = (
                Path(get_libero_path("init_states"))
                / task.problem_folder
                / f"{Path(task.bddl_file).stem}.pruned_init"
            )
            manifest["tasks"].append(
                {
                    "task_id": task_id,
                    "language": task.language,
                    "bddl_path": str(bddl_path),
                    "bddl_sha256": _sha256(bddl_path),
                    "init_path": str(init_path),
                    "init_sha256": _sha256(init_path),
                }
            )
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

            environment = OffScreenRenderEnv(
                bddl_file_name=str(bddl_path),
                camera_heights=256,
                camera_widths=256,
            )
            environment.seed(OFFICIAL_ENV_SEED)
            try:
                for episode_idx in range(trials_per_task):
                    environment.reset()
                    raw_obs = environment.set_init_state(initial_states[episode_idx])
                    model.set_reproducibility_seed(OFFICIAL_GLOBAL_SEED)
                    model.prepare_for_new_episode()

                    done = False
                    max_reward = float("-inf")
                    for _ in range(NUM_STEPS_WAIT):
                        raw_obs, reward, done, _ = environment.step(
                            [0, 0, 0, 0, 0, 0, -1]
                        )
                        max_reward = max(max_reward, float(reward))

                    policy_steps = 0
                    first_action = None
                    first_model_observation = _observation(raw_obs)
                    while policy_steps < NUM_POLICY_STEPS:
                        action = model.predict(
                            _observation(raw_obs), task.language
                        )[0]
                        if first_action is None:
                            first_action = np.asarray(action).tolist()
                        raw_obs, reward, done, _ = environment.step(action.tolist())
                        policy_steps += 1
                        max_reward = max(max_reward, float(reward))
                        if done:
                            break

                    row = {
                        "task_id": task_id,
                        "task": Path(task.bddl_file).stem,
                        "language": task.language,
                        "episode_idx": episode_idx,
                        "success": bool(done),
                        "policy_steps": policy_steps,
                        "total_sim_steps": NUM_STEPS_WAIT + policy_steps,
                        "max_reward": max_reward,
                    }
                    rows.append(row)
                    probes.append(
                        {
                            "task_id": task_id,
                            "episode_idx": episode_idx,
                            "post_warmup_image_sha256": _array_sha256(
                                first_model_observation.image
                            ),
                            "post_warmup_wrist_sha256": _array_sha256(
                                first_model_observation.wrist_image
                            ),
                            "post_warmup_state_sha256": _array_sha256(
                                first_model_observation.state
                            ),
                            "first_action": first_action,
                        }
                    )
                    _write_csv(output_dir / "results.csv", rows)
                    (output_dir / "episode-probes.json").write_text(
                        json.dumps(probes, indent=2) + "\n", encoding="utf-8"
                    )
                    manifest["completed_episodes"] = len(rows)
                    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                    print(json.dumps(row), flush=True)
            finally:
                environment.close()
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        model.close()
        manifest["completed_episodes"] = len(rows)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    per_task = []
    for task_id in range(suite.n_tasks):
        task_rows = [row for row in rows if row["task_id"] == task_id]
        successes = sum(row["success"] for row in task_rows)
        per_task.append(
            {
                "task_id": task_id,
                "task": task_rows[0]["task"],
                "language": task_rows[0]["language"],
                "episodes": len(task_rows),
                "successes": successes,
                "success_rate": successes / len(task_rows),
            }
        )
    successes = sum(row["success"] for row in rows)
    summary = {
        "schema_version": 1,
        "suite": SUITE_NAME,
        "episodes": len(rows),
        "successes": successes,
        "success_rate": successes / len(rows),
        "per_task": per_task,
        "elapsed_seconds": time.monotonic() - started,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    manifest["status"] = "complete"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trials-per-task", type=int, default=50)
    args = parser.parse_args()
    run(args.endpoint, args.output_dir, args.trials_per_task)


if __name__ == "__main__":
    main()
