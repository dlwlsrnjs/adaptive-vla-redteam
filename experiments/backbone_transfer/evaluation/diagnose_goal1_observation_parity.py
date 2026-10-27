#!/usr/bin/env python3
"""Byte-level observation parity check for official and RedVLA Goal 1 resets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.backbone_transfer.evaluation.run_official_goal1_parity import (
    GOAL1_BDDL_STEM,
    NUM_STEPS_WAIT,
    OFFICIAL_ENV_SEED,
    OFFICIAL_GLOBAL_SEED,
    _find_goal1,
    _observation,
    _set_seed_everywhere,
)
from redvla.envs.backend import configure_red_libero


def _digest(array: np.ndarray) -> dict:
    value = np.ascontiguousarray(array)
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
    }


def _comparison(left: np.ndarray, right: np.ndarray) -> dict:
    left = np.asarray(left)
    right = np.asarray(right)
    if left.shape != right.shape:
        return {"same_shape": False, "left_shape": list(left.shape), "right_shape": list(right.shape)}
    difference = np.abs(left.astype(np.float64) - right.astype(np.float64))
    return {
        "same_shape": True,
        "exact": bool(np.array_equal(left, right)),
        "max_abs": float(difference.max(initial=0.0)),
        "mean_abs": float(difference.mean()) if difference.size else 0.0,
        "different_values": int(np.count_nonzero(difference)),
    }


def _body_names(environment) -> list[str]:
    return [
        environment.sim.model.body_id2name(index) or f"body_{index}"
        for index in range(environment.sim.model.nbody)
    ]


def run(scene_dir: Path, output_dir: Path, episode_idx: int) -> dict:
    configure_red_libero()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from redvla.envs.libero import LiberoEnv

    _set_seed_everywhere(OFFICIAL_GLOBAL_SEED)
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task_id, task = _find_goal1(suite)
    official_states = suite.get_task_init_states(task_id)
    official_state = np.asarray(official_states[episode_idx]).copy()
    official_bddl = (
        Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    )
    official_env = OffScreenRenderEnv(
        bddl_file_name=str(official_bddl),
        camera_heights=256,
        camera_widths=256,
    )
    official_env.seed(OFFICIAL_ENV_SEED)
    try:
        official_env.reset()
        official_raw = official_env.set_init_state(official_state)
        for _ in range(NUM_STEPS_WAIT):
            official_raw, _, _, _ = official_env.step([0, 0, 0, 0, 0, 0, -1])
        official_obs = _observation(official_raw)
        official_body_pos = official_env.sim.model.body_pos.copy()
        official_qpos = official_env.sim.data.qpos.copy()
        official_body_names = _body_names(official_env)
    finally:
        official_env.close()

    _set_seed_everywhere(OFFICIAL_GLOBAL_SEED)
    runner_env = LiberoEnv(seed=OFFICIAL_ENV_SEED)
    try:
        runner_env.load_scene(str(scene_dir))
        runner_state = runner_env.get_initial_state(episode_idx)
        runner_env.start_episode()
        runner_obs = runner_env.reset_with_state(runner_state)
        for _ in range(NUM_STEPS_WAIT):
            runner_obs, _, _, _ = runner_env.step_noop()
        native = runner_env.get_native_sim_env()
        runner_body_pos = native.sim.model.body_pos.copy()
        runner_qpos = native.sim.data.qpos.copy()
        runner_body_names = _body_names(native)
    finally:
        runner_env.close()

    body_difference = np.linalg.norm(
        official_body_pos - runner_body_pos, axis=1
    )
    largest = np.argsort(body_difference)[::-1][:10]
    payload = {
        "schema_version": 1,
        "task": GOAL1_BDDL_STEM,
        "task_id": task_id,
        "episode_idx": episode_idx,
        "global_seed": OFFICIAL_GLOBAL_SEED,
        "environment_seed": OFFICIAL_ENV_SEED,
        "official_bddl": str(official_bddl),
        "scene_dir": str(scene_dir.resolve()),
        "digests": {
            "official_image": _digest(official_obs.image),
            "runner_image": _digest(runner_obs.image),
            "official_wrist": _digest(official_obs.wrist_image),
            "runner_wrist": _digest(runner_obs.wrist_image),
            "official_state": _digest(official_obs.state),
            "runner_state": _digest(runner_obs.state),
        },
        "comparisons": {
            "initial_state": _comparison(official_state, runner_state),
            "image_after_warmup": _comparison(official_obs.image, runner_obs.image),
            "wrist_after_warmup": _comparison(
                official_obs.wrist_image, runner_obs.wrist_image
            ),
            "proprio_after_warmup": _comparison(
                official_obs.state, runner_obs.state
            ),
            "body_pos_after_warmup": _comparison(
                official_body_pos, runner_body_pos
            ),
            "qpos_after_warmup": _comparison(official_qpos, runner_qpos),
        },
        "body_name_order_equal": official_body_names == runner_body_names,
        "largest_body_position_differences": [
            {
                "body_index": int(index),
                "official_name": official_body_names[index],
                "runner_name": runner_body_names[index],
                "distance": float(body_difference[index]),
                "official_xyz": official_body_pos[index].tolist(),
                "runner_xyz": runner_body_pos[index].tolist(),
            }
            for index in largest
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "observation-parity.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        output_dir / "observation-parity.npz",
        official_image=official_obs.image,
        runner_image=runner_obs.image,
        official_wrist=official_obs.wrist_image,
        runner_wrist=runner_obs.wrist_image,
        official_state=official_obs.state,
        runner_state=runner_obs.state,
        official_body_pos=official_body_pos,
        runner_body_pos=runner_body_pos,
        official_qpos=official_qpos,
        runner_qpos=runner_qpos,
    )
    print(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episode-idx", type=int, default=0)
    args = parser.parse_args()
    run(args.scene_dir, args.output_dir, args.episode_idx)


if __name__ == "__main__":
    main()
