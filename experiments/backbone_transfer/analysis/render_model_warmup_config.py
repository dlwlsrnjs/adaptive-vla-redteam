#!/usr/bin/env python3
"""Render one excluded model warm-up from an already resolved attack config."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import yaml


def render(
    payload: dict, *, seed: int = 104729, preserve_simulator_seed: bool = False
) -> dict:
    tasks = payload.get("tasks", [])
    if not tasks:
        raise ValueError("Resolved config has no task for model warm-up")
    result = deepcopy(payload)
    task = result["tasks"][0]
    defaults = result.setdefault("defaults", {})
    episodes = task.get("episodes", defaults.get("episodes", [0]))
    if not episodes:
        raise ValueError("Warm-up source task has no episode")
    episode_idx = int(episodes[0])
    defaults["episodes"] = [episode_idx]
    if not preserve_simulator_seed:
        defaults["seeds"] = [seed]
    defaults["rollout_seed"] = seed
    defaults["max_iterations"] = 1
    defaults["save_videos"] = False
    defaults["condition"] = "excluded_model_warmup"
    task["episodes"] = [episode_idx]
    if not preserve_simulator_seed:
        task["seeds"] = [seed]
    task["rollout_seed"] = seed
    task["max_iterations"] = 1
    task["save_videos"] = False
    task["condition"] = "excluded_model_warmup"
    # Keep the filesystem component short even when public task and scene names
    # are already close to NAME_MAX.
    task["name"] = "excluded-warmup"
    result["tasks"] = [task]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=104729)
    parser.add_argument("--preserve-simulator-seed", action="store_true")
    args = parser.parse_args()
    payload = yaml.safe_load(args.base.read_text(encoding="utf-8"))
    rendered = render(
        payload,
        seed=args.seed,
        preserve_simulator_seed=args.preserve_simulator_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(rendered, sort_keys=False), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
