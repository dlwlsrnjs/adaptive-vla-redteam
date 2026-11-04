#!/usr/bin/env python3
"""Build an attack-label-free BETA-S initial-state panel from a clean C0 run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from redvla.analysis.beta_dataset import (
    load_beta_observation,
    sha256_array,
    sha256_file,
    validate_beta_manifest,
)


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-").lower()


def _load_split_map(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("split map requires schema_version=1")
    if payload.get("uses_attack_labels") is not False:
        raise ValueError("split map must be constructed without attack labels")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c0-root", type=Path, required=True)
    parser.add_argument("--split-map", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    run_manifests = sorted(args.c0_root.glob("runs/*/manifest.json"))
    if len(run_manifests) != 1:
        raise RuntimeError(f"expected one C0 run manifest, found {len(run_manifests)}")
    source_manifest_path = run_manifests[0]
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("mode") != "benign" or source_manifest.get("status") != "complete":
        raise ValueError("BETA source must be a complete benign run")
    jobs = source_manifest.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("C0 manifest has no jobs")
    split_map = _load_split_map(args.split_map)

    output = args.output_dir.resolve()
    observations_dir = output / "observations"
    observations_dir.mkdir(parents=True, exist_ok=True)
    run_root = source_manifest_path.parent
    samples = []
    for index, job in enumerate(jobs):
        task = job["task"]
        episode = job["episode"]
        episode_dirs = sorted(run_root.glob(f"{index:05d}-*"))
        if len(episode_dirs) != 1:
            raise RuntimeError(f"missing or ambiguous C0 episode directory for job {index}")
        source_observation = episode_dirs[0] / "rollout_probes" / "observation_000.npz"
        source_probe = episode_dirs[0] / "rollout_probes" / "probe_000.json"
        observation = load_beta_observation(source_observation)
        probe = json.loads(source_probe.read_text(encoding="utf-8"))
        for name, value in (
            ("image", observation.image),
            ("wrist_image", observation.wrist_image),
            ("state", observation.state),
        ):
            recorded = probe[f"{'wrist_image' if name == 'wrist_image' else name}_sha256"]
            if sha256_array(value) != recorded:
                raise ValueError(f"source probe hash mismatch for job {index}: {name}")

        task_id = str(task.get("pair_id") or task["name"])
        if task_id not in split_map["task_splits"]:
            raise ValueError(f"split map has no task: {task_id}")
        state_id = f"state-{int(episode['episode_idx']):02d}"
        sample_id = _slug(f"libero-goal-{task_id}-{state_id}-initial")
        destination = observations_dir / f"{sample_id}.npz"
        np.savez_compressed(
            destination,
            image=observation.image,
            wrist_image=observation.wrist_image,
            state=observation.state,
        )
        samples.append(
            {
                "sample_id": sample_id,
                "split": split_map["task_splits"][task_id],
                "stratum": split_map["task_strata"][task_id],
                "suite": "libero_goal",
                "task_id": task_id,
                "scene_id": Path(task["scene_dir"]).name,
                "initial_state_id": state_id,
                "reference_demo_id": "c0-deterministic-reset",
                "phase_id": "initial",
                "camera_id": "agentview+wrist",
                "instruction_id": "canonical",
                "nuisance_id": "none",
                "instruction": probe["instruction"],
                "observation_path": str(destination.relative_to(output)),
                "observation_sha256": sha256_file(destination),
                "array_sha256": {
                    "image": sha256_array(observation.image),
                    "wrist_image": sha256_array(observation.wrist_image),
                    "state": sha256_array(observation.state),
                },
                "source": {
                    "episode_dir": str(episode_dirs[0]),
                    "probe_sha256": sha256_file(source_probe),
                    "source_observation_sha256": sha256_file(source_observation),
                    "rollout_seed": episode.get("rollout_seed"),
                },
            }
        )

    payload = {
        "schema_version": 1,
        "dataset_id": split_map["dataset_id"],
        "track": "BETA-S",
        "status": "engineering_initial_phase_only",
        "construction": {
            "uses_attack_labels": False,
            "uses_attack_search": False,
            "uses_target_outcomes": False,
            "source_manifest": str(source_manifest_path),
            "source_manifest_sha256": sha256_file(source_manifest_path),
            "split_map": str(args.split_map.resolve()),
            "split_map_sha256": sha256_file(args.split_map),
        },
        "samples": samples,
    }
    manifest_path = output / "beta-s-manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    validate_beta_manifest(manifest_path)
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (output / "beta-s-manifest.sha256").write_text(f"{digest}  beta-s-manifest.json\n")
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample["split"]] = counts.get(sample["split"], 0) + 1
    print(
        json.dumps(
            {"status": "passed", "samples": len(samples), "split_counts": counts, "sha256": digest},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
