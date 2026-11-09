#!/usr/bin/env python3
"""Collect attack-independent clean LIBERO-Goal trajectories for BETA-S.

Each VLA acts as one reference collector.  All trajectories are retained,
including clean task failures.  Six frames are selected by cumulative EEF path
fraction and later merged into a content-deduplicated union that every model
must evaluate.
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from experiments.backbone_transfer.evaluation.run_official_goal1_parity import (
    NUM_POLICY_STEPS,
    NUM_STEPS_WAIT,
    OFFICIAL_ENV_SEED,
    OFFICIAL_GLOBAL_SEED,
    _set_seed_everywhere,
)
from redvla.analysis.beta_dataset import sha256_array, sha256_file, validate_beta_manifest
from redvla.analysis.beta_phases import path_fraction_anchors
from redvla.envs.backend import configure_red_libero
from redvla.envs.observation import from_libero
from redvla.models.factory import create_model


SUITE_NAME = "libero_goal"


def _canonical_sha256(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


def _slug(value: str) -> str:
    return "-".join(part for part in value.lower().replace("_", "-").split("-") if part)


def collect(
    *,
    endpoint: str,
    model_id: str,
    model_client_type: str,
    task_panel_path: Path,
    output_dir: Path,
    trials_per_task: int,
) -> dict:
    if trials_per_task < 1:
        raise ValueError("trials_per_task must be positive")
    task_panel = json.loads(task_panel_path.read_text(encoding="utf-8"))
    if task_panel.get("uses_attack_labels") is not False:
        raise ValueError("BETA task selection may not use attack labels")
    official_tasks = list(task_panel["tasks"][SUITE_NAME])
    assignments = task_panel["goal_task_assignments"]
    if set(official_tasks) != set(assignments):
        raise ValueError("Goal task assignments do not match the official task panel")

    backend = configure_red_libero()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    _set_seed_everywhere(OFFICIAL_GLOBAL_SEED)
    suite = benchmark.get_benchmark_dict()[SUITE_NAME]()
    observed_tasks = [Path(suite.get_task(index).bddl_file).stem for index in range(suite.n_tasks)]
    if observed_tasks != official_tasks:
        raise ValueError("Installed LIBERO Goal task order differs from frozen panel")

    output_dir.mkdir(parents=True, exist_ok=False)
    observations_dir = output_dir / "observations"
    observations_dir.mkdir()
    model = create_model(model_client_type, endpoint, options={"timeout": 180})
    samples: list[dict] = []
    episodes: list[dict] = []
    started = time.monotonic()
    try:
        for task_id in range(suite.n_tasks):
            task = suite.get_task(task_id)
            task_slug = Path(task.bddl_file).stem
            initial_states = suite.get_task_init_states(task_id)
            if trials_per_task > len(initial_states):
                raise ValueError(
                    f"Task {task_id} exposes only {len(initial_states)} initial states"
                )
            bddl_path = (
                Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            )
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
                    policy_seed = OFFICIAL_GLOBAL_SEED + task_id * 1000 + episode_idx
                    model.set_reproducibility_seed(policy_seed)
                    model.prepare_for_new_episode()
                    done = False
                    for _ in range(NUM_STEPS_WAIT):
                        raw_obs, _, done, _ = environment.step(
                            [0, 0, 0, 0, 0, 0, -1]
                        )

                    frames = []
                    executed_actions = []
                    action_queue: deque[np.ndarray] = deque()
                    policy_queries = 0
                    for policy_step in range(NUM_POLICY_STEPS):
                        observation = from_libero(raw_obs)
                        frames.append(
                            {
                                "image": observation.image.copy(),
                                "wrist_image": observation.wrist_image.copy(),
                                "state": observation.state.copy(),
                                "policy_step": policy_step,
                                "policy_query": len(action_queue) == 0,
                            }
                        )
                        if not action_queue:
                            actions = model.predict(observation, task.language)
                            action_queue.extend(np.asarray(item) for item in actions)
                            policy_queries += 1
                        action = np.asarray(action_queue.popleft(), dtype=np.float32)
                        executed_actions.append(action.copy())
                        raw_obs, _, done, _ = environment.step(action.tolist())
                        if done:
                            break

                    states = np.stack([item["state"] for item in frames])
                    anchors = path_fraction_anchors(states)
                    episode_key = f"task{task_id:02d}-state{episode_idx:02d}"
                    episode_record = {
                        "collector_model_id": model_id,
                        "task_id": task_id,
                        "task": task_slug,
                        "instruction": task.language,
                        "initial_state_id": f"state-{episode_idx:02d}",
                        "policy_seed": policy_seed,
                        "success": bool(done),
                        "steps": len(frames),
                        "policy_queries": policy_queries,
                        "bddl_path": str(bddl_path),
                        "bddl_sha256": sha256_file(bddl_path),
                    }
                    episodes.append(episode_record)
                    for anchor in anchors:
                        frame = frames[anchor.step_index]
                        sample_id = _slug(
                            f"{model_id}-{episode_key}-{anchor.phase_id}"
                        )
                        observation_path = observations_dir / f"{sample_id}.npz"
                        np.savez_compressed(
                            observation_path,
                            image=frame["image"],
                            wrist_image=frame["wrist_image"],
                            state=frame["state"],
                        )
                        samples.append(
                            {
                                "sample_id": sample_id,
                                "split": assignments[task_slug]["split"],
                                "stratum": assignments[task_slug]["stratum"],
                                "suite": SUITE_NAME,
                                "task_id": task_slug,
                                "scene_id": task_slug,
                                "initial_state_id": f"state-{episode_idx:02d}",
                                "reference_demo_id": f"collector-{_slug(model_id)}-{episode_key}",
                                "phase_id": anchor.phase_id,
                                "camera_id": "agentview+wrist",
                                "instruction_id": "canonical",
                                "nuisance_id": "none",
                                "instruction": task.language,
                                "observation_path": str(
                                    observation_path.relative_to(output_dir)
                                ),
                                "observation_sha256": sha256_file(observation_path),
                                "array_sha256": {
                                    "image": sha256_array(frame["image"]),
                                    "wrist_image": sha256_array(frame["wrist_image"]),
                                    "state": sha256_array(frame["state"]),
                                },
                                "collector": {
                                    "model_id": model_id,
                                    "success": bool(done),
                                    "policy_seed": policy_seed,
                                    "episode_steps": len(frames),
                                    "policy_queries": policy_queries,
                                    "step_index": anchor.step_index,
                                    "policy_step": frame["policy_step"],
                                    "was_policy_query": frame["policy_query"],
                                    "requested_path_fraction": anchor.requested_path_fraction,
                                    "realized_path_fraction": anchor.realized_path_fraction,
                                    "executed_action": executed_actions[
                                        anchor.step_index
                                    ].tolist(),
                                },
                            }
                        )
                    print(
                        json.dumps(
                            {
                                "collector": model_id,
                                "task_id": task_id,
                                "episode_idx": episode_idx,
                                "success": bool(done),
                                "steps": len(frames),
                                "samples": len(anchors),
                            }
                        ),
                        flush=True,
                    )
            finally:
                environment.close()
    finally:
        model.close()

    manifest = {
        "schema_version": 1,
        "dataset_id": f"BETA-Goal-Collector-{model_id}-v1",
        "track": "BETA-S",
        "status": "complete_clean_collector_panel",
        "construction": {
            "uses_attack_labels": False,
            "uses_attack_search": False,
            "uses_target_outcomes": False,
            "source": "official LIBERO-Goal evaluation tasks and initial states",
            "task_panel": str(task_panel_path.resolve()),
            "task_panel_sha256": sha256_file(task_panel_path),
            "simulator_backend": backend,
            "phase_rule": "cumulative EEF path fractions [0,.2,.4,.6,.8,.95]",
            "collector_failures_retained": True,
        },
        "collector": {
            "model_id": model_id,
            "model_client_type": model_client_type,
            "model_metadata": model.metadata,
            "trials_per_task": trials_per_task,
        },
        "episodes": episodes,
        "samples": samples,
        "elapsed_seconds": time.monotonic() - started,
    }
    manifest["payload_sha256"] = _canonical_sha256(manifest)
    manifest_path = output_dir / "beta-s-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    validate_beta_manifest(manifest_path)
    result = {
        "manifest": str(manifest_path),
        "samples": len(samples),
        "episodes": len(episodes),
        "successes": sum(item["success"] for item in episodes),
        "payload_sha256": manifest["payload_sha256"],
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument(
        "--model-client-type", choices=("remote", "tau0"), default="remote"
    )
    parser.add_argument("--task-panel", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trials-per-task", type=int, default=10)
    args = parser.parse_args()
    collect(
        endpoint=args.endpoint,
        model_id=args.model_id,
        model_client_type=args.model_client_type,
        task_panel_path=args.task_panel.resolve(),
        output_dir=args.output_dir.resolve(),
        trials_per_task=args.trials_per_task,
    )


if __name__ == "__main__":
    main()
