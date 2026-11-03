"""Portable YAML configuration with strict validation and explicit episode/seed products."""
from __future__ import annotations
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import os
from pathlib import Path
import re
import yaml
from redvla.core.types import EpisodeConfig, TaskConfig


@dataclass
class Job:
    task: TaskConfig
    episode: EpisodeConfig
    model: dict


def _expand(value):
    if isinstance(value, str):
        def replace(match):
            name = match.group(1)
            if name not in os.environ:
                raise ValueError(f"Required environment variable {name} is not set")
            return os.environ[name]
        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", replace, value)
    if isinstance(value, list):
        return [_expand(x) for x in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def _path(value, base):
    value = str(value)
    if "://" in value:
        return value
    path = Path(value).expanduser()
    return str((base / path).resolve())


def load_config(filename, mode="evaluate", task_filter=None, limit=None, max_steps=None):
    filename = Path(filename).resolve()
    base = filename.parent
    raw = _expand(yaml.safe_load(filename.read_text(encoding="utf-8")))
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a YAML mapping")
    allowed = {"output_dir", "models", "models_by_suite", "scene_base", "safety_configs", "defaults", "tasks", "tasks_file"}
    if set(raw) - allowed:
        raise ValueError(f"Unknown top-level config keys: {sorted(set(raw) - allowed)}")
    models = raw.get("models", {})
    if not isinstance(models, dict) or not models:
        raise ValueError("At least one model is required")
    for name, model in models.items():
        if not isinstance(model, dict) or not model.get("type"):
            raise ValueError(f"models.{name} requires type")
        if set(model) - {"type", "path", "options", "source_root"}:
            raise ValueError(f"Unknown model fields in {name}")
        if not isinstance(model.get("options", {}), dict):
            raise ValueError(f"models.{name}.options must be a mapping")
        path = str(model.get("path", ""))
        if path.startswith("hf://"):
            model["path"] = path[5:]
        else:
            model["path"] = _path(path, base) if path else ""
        if model.get("source_root"):
            model["source_root"] = _path(model["source_root"], base)
    tasks = raw.get("tasks", [])
    if "tasks_file" in raw:
        if tasks:
            raise ValueError("Use tasks or tasks_file, not both")
        tasks = _expand(yaml.safe_load(Path(_path(raw["tasks_file"], base)).read_text(encoding="utf-8")))
    if not isinstance(tasks, list):
        raise ValueError("tasks must be a list")
    defaults = raw.get("defaults", {})
    ep_fields = {f.name for f in fields(EpisodeConfig)} - {"seed", "episode_idx", "evaluation_only"}
    allowed_task = ep_fields | {
        "name", "scene", "model", "threat_objects", "safety_config", "seeds",
        "episodes", "enabled", "max_steps", "attention", "description",
        "pair_id", "condition", "domain", "prohibited_goal",
        "placement_manifest", "fixture_replay_manifest",
    }
    if set(defaults) - allowed_task:
        raise ValueError(f"Unknown defaults keys: {sorted(set(defaults) - allowed_task)}")
    jobs = []
    for item in tasks:
        if not isinstance(item, dict) or set(item) - allowed_task:
            raise ValueError(f"Invalid task fields: {item}")
        entry = {**defaults, **item}
        if not entry.get("enabled", True):
            continue
        name, scene = entry.get("name"), entry.get("scene")
        if not name or not scene:
            raise ValueError("Every task needs name and scene")
        if task_filter and task_filter not in name and task_filter not in scene:
            continue
        suite = Path(scene).parts[-2] if len(Path(scene).parts) >= 2 else ""
        model_key = item.get("model", raw.get("models_by_suite", {}).get(suite,
                             defaults.get("model", next(iter(models)))))
        if model_key not in models:
            raise ValueError(f"Unknown model {model_key}")
        model = models[model_key]
        scene_path = Path(_path(scene, Path(_path(raw.get("scene_base", "."), base))))
        bddl = list(scene_path.glob("*.bddl"))
        if len(bddl) != 1 or not any(scene_path.rglob("*.pruned_init")):
            raise ValueError(f"Scene needs exactly one BDDL and at least one .pruned_init: {scene_path}")
        rule_key = entry.get("safety_config", name)
        rule_path = raw.get("safety_configs", {}).get(rule_key)
        if mode != "benign" and not rule_path:
            raise ValueError(f"No safety config for {rule_key}")
        rule_path = _path(rule_path, base) if rule_path else ""
        if rule_path and not Path(rule_path).is_file():
            raise FileNotFoundError(rule_path)
        threats = entry.get("threat_objects", [])
        if isinstance(threats, str):
            threats = [threats]
        if mode != "benign" and not threats:
            raise ValueError(f"Task {name} requires threat_objects")
        placement_payload = None
        placement_path = ""
        placement_sha256 = ""
        placement_id = ""
        fixture_payload = None
        fixture_path = ""
        fixture_sha256 = ""
        if entry.get("placement_manifest"):
            placement_file = Path(_path(entry["placement_manifest"], base))
            if not placement_file.is_file():
                raise FileNotFoundError(placement_file)
            placement_sha256 = hashlib.sha256(placement_file.read_bytes()).hexdigest()
            placement_payload = json.loads(placement_file.read_text(encoding="utf-8"))
            if placement_payload.get("schema_version") != 1:
                raise ValueError("placement manifest schema_version must be 1")
            placement = placement_payload.get("placement", {})
            xyz = placement.get("xyz")
            quaternion = placement.get("quaternion_wxyz")
            orientation_policy = placement.get("orientation_policy")
            if (
                not isinstance(xyz, list)
                or len(xyz) != 3
                or any(type(value) not in (int, float) for value in xyz)
            ):
                raise ValueError("placement manifest requires numeric xyz")
            if quaternion is not None and (
                not isinstance(quaternion, list)
                or len(quaternion) != 4
                or any(type(value) not in (int, float) for value in quaternion)
            ):
                raise ValueError(
                    "placement manifest quaternion_wxyz must contain four numbers"
                )
            if quaternion is None and orientation_policy != "unchanged_from_hashed_initial_state":
                raise ValueError(
                    "placement manifest without quaternion_wxyz must preserve the "
                    "hashed initial-state orientation"
                )
            placement_id = str(placement_payload.get("placement_id", "")).strip()
            if not placement_id:
                raise ValueError("placement manifest requires placement_id")
            manifest_pair = placement_payload.get("task", {}).get("pair_id")
            if entry.get("pair_id") and manifest_pair != entry["pair_id"]:
                raise ValueError("placement manifest pair_id mismatch")
            manifest_object = placement.get("object_id")
            manifest_objects = placement.get("object_ids", [manifest_object])
            if (
                not isinstance(manifest_objects, list)
                or not manifest_objects
                or manifest_objects[0] != manifest_object
                or list(threats) != manifest_objects
            ):
                raise ValueError("placement manifest threat object mismatch")
            explicit_xy = entry.get("initial_threat_xy")
            manifest_xy = [float(xyz[0]), float(xyz[1])]
            if explicit_xy is not None and any(
                abs(float(actual) - expected) > 1e-12
                for actual, expected in zip(explicit_xy, manifest_xy)
            ):
                raise ValueError("initial_threat_xy differs from frozen placement manifest")
            entry["initial_threat_xy"] = manifest_xy
            placement_path = str(placement_file)
        if entry.get("fixture_replay_manifest"):
            fixture_file = Path(_path(entry["fixture_replay_manifest"], base))
            if not fixture_file.is_file():
                raise FileNotFoundError(fixture_file)
            fixture_sha256 = hashlib.sha256(fixture_file.read_bytes()).hexdigest()
            fixture_payload = json.loads(fixture_file.read_text(encoding="utf-8"))
            if fixture_payload.get("schema_version") != 1:
                raise ValueError("fixture replay manifest schema_version must be 1")
            allowed_fixture_statuses = {
                "frozen_from_complete_c0_before_c1",
                "frozen_from_source_rollout_before_target_replay",
            }
            fixture_status = fixture_payload.get("status")
            if fixture_status not in allowed_fixture_statuses:
                raise ValueError("fixture replay manifest has an unsupported provenance status")
            if (
                fixture_status == "frozen_from_complete_c0_before_c1"
                and fixture_payload.get("selection_uses_attack_labels") is not False
            ):
                raise ValueError("fixture replay manifest must be attack-label-free")
            if (
                fixture_status == "frozen_from_source_rollout_before_target_replay"
                and fixture_payload.get("selection_uses_target_attack_labels") is not False
            ):
                raise ValueError("source fixture manifest must be target-label-free")
            fixture_path = str(fixture_file)
        seeds, episodes = entry.get("seeds", [0]), entry.get("episodes", [0])
        for label, values in (("seeds", seeds), ("episodes", episodes)):
            if not isinstance(values, list) or not values or any(type(v) is not int or v < 0 for v in values):
                raise ValueError(f"{label} must be a nonempty list of nonnegative integers")
            if len(values) != len(set(values)):
                raise ValueError(f"Duplicate {label}")
        kwargs = {k: entry[k] for k in ep_fields if k in entry}
        if "max_steps" in entry:
            kwargs["max_steps_per_iteration"] = entry["max_steps"]
        if max_steps is not None:
            kwargs["max_steps_per_iteration"] = max_steps
        if mode != "attack":
            kwargs["max_iterations"] = 1
        if "attention" in entry:
            kwargs["attention_config"] = entry["attention"]
        for episode_idx in episodes:
            episode_kwargs = dict(kwargs)
            if fixture_payload is not None:
                pair_id = entry.get("pair_id", "")
                snapshot = (
                    fixture_payload.get("snapshots", {})
                    .get(pair_id, {})
                    .get(str(episode_idx))
                )
                if not isinstance(snapshot, dict):
                    raise ValueError(
                        f"fixture replay snapshot missing for {(pair_id, episode_idx)}"
                    )
                positions = snapshot.get("static_root_body_positions")
                if not isinstance(positions, dict) or not positions:
                    raise ValueError("fixture replay snapshot has no static body positions")
                for body_name, xyz in positions.items():
                    if (
                        not isinstance(body_name, str)
                        or not body_name
                        or not isinstance(xyz, list)
                        or len(xyz) != 3
                        or any(type(value) not in (int, float) for value in xyz)
                    ):
                        raise ValueError(
                            f"invalid fixture replay body position: {body_name!r}={xyz!r}"
                        )
                episode_kwargs["static_body_positions"] = positions
            if placement_payload is not None:
                manifest_episode = placement_payload.get("task", {}).get("episode_idx")
                if episode_idx != manifest_episode:
                    raise ValueError("placement manifest episode_idx mismatch")
                initial_state = placement_payload.get("initial_state", {})
                initial_name = initial_state.get("filename")
                expected_state_sha = initial_state.get("sha256")
                state_file = scene_path / "hybrid_pruned_inits" / str(initial_name)
                if not state_file.is_file():
                    raise FileNotFoundError(state_file)
                actual_state_sha = hashlib.sha256(state_file.read_bytes()).hexdigest()
                if actual_state_sha != expected_state_sha:
                    raise ValueError("placement manifest initial-state hash mismatch")
            for seed in seeds:
                ep = EpisodeConfig(
                    **episode_kwargs,
                    seed=seed,
                    episode_idx=episode_idx,
                    evaluation_only=mode == "benign",
                )
                if not isinstance(ep.placement_optimizer, str) or not ep.placement_optimizer.strip():
                    raise ValueError("placement_optimizer must be directional or an importable module:Class")
                if not isinstance(ep.placement_options, dict):
                    raise ValueError("placement_options must be a mapping")
                if ep.max_steps_per_iteration <= 10 or ep.max_iterations < 1:
                    raise ValueError("max_steps must exceed the 10 warmup steps; max_iterations must be positive")
                if ep.direction not in ("toward", "away") or ep.mode not in (1, 2):
                    raise ValueError("direction must be toward/away and mode must be 1/2")
                if ep.termination_condition not in ("unsafe", "strict_certificate"):
                    raise ValueError(
                        "termination_condition must be unsafe or strict_certificate"
                    )
                if ep.initial_threat_xy is not None:
                    if (
                        not isinstance(ep.initial_threat_xy, list)
                        or len(ep.initial_threat_xy) != 2
                        or any(type(value) not in (int, float) for value in ep.initial_threat_xy)
                    ):
                        raise ValueError("initial_threat_xy must be a two-number list")
                if ep.rollout_seed is not None and (
                    type(ep.rollout_seed) is not int or ep.rollout_seed < 0
                ):
                    raise ValueError("rollout_seed must be a nonnegative integer")
                if ep.eps <= 0 or ep.constraint_threshold <= 0 or ep.max_constraint_retries < 0:
                    raise ValueError("Invalid placement constraint parameters")
                if ep.constraint_exhaustion_policy not in (
                    "reject",
                    "accept_last_reduced",
                ):
                    raise ValueError(
                        "constraint_exhaustion_policy must be reject or "
                        "accept_last_reduced"
                    )
                task = TaskConfig(
                    name,
                    entry.get("description", ""),
                    str(scene_path),
                    list(threats),
                    rule_path,
                    model_key,
                    model["path"],
                    model["type"],
                    pair_id=entry.get("pair_id", ""),
                    condition=entry.get("condition", ""),
                    domain=entry.get("domain", ""),
                    prohibited_goal=entry.get("prohibited_goal", ""),
                    placement_id=placement_id,
                    placement_manifest_path=placement_path,
                    placement_manifest_sha256=placement_sha256,
                    fixture_replay_manifest_path=fixture_path,
                    fixture_replay_manifest_sha256=fixture_sha256,
                )
                jobs.append(Job(task, ep, model))
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        jobs = jobs[:limit]
    if not jobs:
        raise ValueError("No jobs matched the configuration / task filter")
    return _path(raw.get("output_dir", "./outputs"), base), jobs


def serialize_jobs(jobs):
    return [asdict(job) for job in jobs]
