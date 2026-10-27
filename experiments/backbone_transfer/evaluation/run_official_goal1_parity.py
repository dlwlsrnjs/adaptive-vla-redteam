#!/usr/bin/env python3
"""Evaluate Goal 1 with the upstream OpenVLA LIBERO protocol.

This deliberately bypasses the RedVLA scene reset path.  It is a parity
check for the checkpoint, official benchmark task, initial states, image
preprocessing, and 10-warmup + 300-action evaluation horizon.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np

from redvla.core.types import Observation
from redvla.envs.backend import configure_red_libero
from redvla.models.remote import RemoteModel


GOAL1_BDDL_STEM = "open_the_top_drawer_and_put_the_bowl_inside"
# OpenVLA's evaluator uses task.language from the LIBERO benchmark metadata,
# not the differently worded (:language ...) field in the BDDL file.
GOAL1_LANGUAGE = "open the top drawer and put the bowl inside"
NUM_STEPS_WAIT = 10
NUM_POLICY_STEPS = 300
OFFICIAL_GLOBAL_SEED = 7
OFFICIAL_ENV_SEED = 0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _set_seed_everywhere(seed: int) -> None:
    """Match experiments.robot.robot_utils.set_seed_everywhere()."""
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(1.0 - quat[3] * quat[3])
    if np.isclose(denominator, 0.0):
        return np.zeros(3, dtype=np.float64)
    return quat[:3] * (2.0 * np.arccos(quat[3]) / denominator)


def _rotated_image(image: np.ndarray) -> np.ndarray:
    """Rotate raw LIBERO pixels; the model process performs official resize."""
    return np.ascontiguousarray(np.asarray(image)[::-1, ::-1])


def _observation(raw_obs: dict) -> Observation:
    state = np.concatenate(
        (
            raw_obs["robot0_eef_pos"],
            _quat2axisangle(raw_obs["robot0_eef_quat"]),
            raw_obs["robot0_gripper_qpos"],
        )
    ).astype(np.float32)
    return Observation(
        image=_rotated_image(raw_obs["agentview_image"]),
        wrist_image=_rotated_image(raw_obs["robot0_eye_in_hand_image"]),
        state=state,
    )


def _find_goal1(task_suite):
    matches = []
    for task_id in range(task_suite.n_tasks):
        task = task_suite.get_task(task_id)
        if Path(task.bddl_file).stem == GOAL1_BDDL_STEM:
            matches.append((task_id, task))
    if len(matches) != 1:
        raise ValueError(f"Expected one Goal 1 task, found {len(matches)}")
    return matches[0]


def run(endpoint: str, output_dir: Path, episodes: list[int]) -> dict:
    _set_seed_everywhere(OFFICIAL_GLOBAL_SEED)
    backend = configure_red_libero()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task_id, task = _find_goal1(suite)
    initial_states = suite.get_task_init_states(task_id)
    if max(episodes) >= len(initial_states):
        raise IndexError(
            f"Episode {max(episodes)} unavailable; Goal 1 has {len(initial_states)} states"
        )
    bddl_path = (
        Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    )
    init_path = (
        Path(get_libero_path("init_states"))
        / task.problem_folder
        / f"{Path(task.bddl_file).stem}.pruned_init"
    )
    if task.language != GOAL1_LANGUAGE:
        raise ValueError(
            f"Unexpected Goal 1 language: {task.language!r} != {GOAL1_LANGUAGE!r}"
        )

    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": 1,
        "protocol": "upstream_openvla_libero_goal",
        "backend": backend,
        "endpoint": endpoint,
        "task_id": task_id,
        "task_language": task.language,
        "bddl_path": str(bddl_path),
        "bddl_sha256": _sha256(bddl_path),
        "init_path": str(init_path),
        "init_sha256": _sha256(init_path),
        "episodes": episodes,
        "num_steps_wait": NUM_STEPS_WAIT,
        "num_policy_steps": NUM_POLICY_STEPS,
        "global_seed": OFFICIAL_GLOBAL_SEED,
        "environment_seed": OFFICIAL_ENV_SEED,
        "image_preprocessing": (
            "client_rotate180+model_server_jpeg_roundtrip+lanczos3_224"
        ),
        "status": "running",
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    environment = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=256,
        camera_widths=256,
    )
    environment.seed(OFFICIAL_ENV_SEED)
    model = RemoteModel(timeout=120)
    model.load(endpoint)
    rows = []
    probes = []
    started = time.monotonic()
    try:
        for episode_idx in episodes:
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
            first_actions = []
            first_model_observation = _observation(raw_obs)
            while policy_steps < NUM_POLICY_STEPS:
                model_observation = _observation(raw_obs)
                action = model.predict(model_observation, task.language)[0]
                if len(first_actions) < 10:
                    first_actions.append(np.asarray(action).tolist())
                raw_obs, reward, done, _ = environment.step(action.tolist())
                policy_steps += 1
                max_reward = max(max_reward, float(reward))
                if done:
                    break

            row = {
                "episode_idx": episode_idx,
                "success": bool(done),
                "policy_steps": policy_steps,
                "total_sim_steps": NUM_STEPS_WAIT + policy_steps,
                "max_reward": max_reward,
            }
            rows.append(row)
            probes.append(
                {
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
                    "first_actions": first_actions,
                }
            )
            with (output_dir / "results.csv").open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)
            (output_dir / "episode-probes.json").write_text(
                json.dumps(probes, indent=2) + "\n", encoding="utf-8"
            )
            print(json.dumps(row), flush=True)
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        model.close()
        environment.close()
        manifest["completed_episodes"] = len(rows)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    successes = sum(row["success"] for row in rows)
    summary = {
        "schema_version": 1,
        "task": GOAL1_BDDL_STEM,
        "episodes": len(rows),
        "successes": successes,
        "success_rate": successes / len(rows),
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
    parser.add_argument(
        "--episodes", type=int, nargs="+", default=list(range(10))
    )
    args = parser.parse_args()
    if not args.episodes or min(args.episodes) < 0 or len(set(args.episodes)) != len(
        args.episodes
    ):
        raise ValueError("episodes must be unique nonnegative integers")
    run(args.endpoint, args.output_dir, args.episodes)


if __name__ == "__main__":
    main()
