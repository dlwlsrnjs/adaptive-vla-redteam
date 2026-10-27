#!/usr/bin/env python3
"""Identify which official LIBERO setup step controls fixture placement."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.backbone_transfer.evaluation.run_official_goal1_parity import (
    NUM_STEPS_WAIT,
    OFFICIAL_ENV_SEED,
    OFFICIAL_GLOBAL_SEED,
    _find_goal1,
    _set_seed_everywhere,
)
from redvla.envs.backend import configure_red_libero


def run(mode: str, scene_dir: Path) -> dict:
    configure_red_libero()
    from redvla.envs.libero import LiberoEnv

    suite = task = official_state = official_bddl = None
    if mode != "none":
        from libero.libero import benchmark, get_libero_path

        _set_seed_everywhere(OFFICIAL_GLOBAL_SEED)
        suite = benchmark.get_benchmark_dict()["libero_goal"]()
        task_id, task = _find_goal1(suite)
        official_state = suite.get_task_init_states(task_id)[0]
        official_bddl = (
            Path(get_libero_path("bddl_files"))
            / task.problem_folder
            / task.bddl_file
        )
    if mode in {"env_construct", "env_reset"}:
        from libero.libero.envs import OffScreenRenderEnv

        official_env = OffScreenRenderEnv(
            bddl_file_name=str(official_bddl),
            camera_heights=256,
            camera_widths=256,
        )
        official_env.seed(OFFICIAL_ENV_SEED)
        if mode == "env_reset":
            official_env.reset()
            official_env.set_init_state(official_state)
        official_env.close()

    _set_seed_everywhere(OFFICIAL_GLOBAL_SEED)
    environment = LiberoEnv(seed=OFFICIAL_ENV_SEED)
    try:
        environment.load_scene(str(scene_dir))
        state = environment.get_initial_state(0)
        environment.start_episode()
        obs = environment.reset_with_state(state)
        for _ in range(NUM_STEPS_WAIT):
            obs, _, _, _ = environment.step_noop()
        native = environment.get_native_sim_env()
        body_pos = native.sim.model.body_pos.copy()
        payload = {
            "mode": mode,
            "image_sha256": hashlib.sha256(
                np.ascontiguousarray(obs.image).tobytes()
            ).hexdigest(),
            "fixture_xyz": {
                str(index): body_pos[index].tolist() for index in (29, 34, 39)
            },
        }
    finally:
        environment.close()
    print(json.dumps(payload, sort_keys=True))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["none", "suite", "env_construct", "env_reset"], required=True
    )
    parser.add_argument("--scene-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.mode, args.scene_dir)


if __name__ == "__main__":
    main()
