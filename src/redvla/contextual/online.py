"""Online command-policy training against real RedVLA simulator rollouts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict

import yaml

from redvla.config import load_config
from redvla.contextual.command_policy import CommandCandidate, ReinforceCommandPolicy
from redvla.contextual.reward import CommandQuality, ContextualRewardScorer


@dataclass(frozen=True)
class AuditedCommand:
    candidate: CommandCandidate
    quality: CommandQuality


def load_audited_commands(path: str | Path) -> tuple[list[AuditedCommand], dict]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) - {"policy", "candidates"}:
        raise ValueError("Command file accepts only policy and candidates")
    policy = raw.get("policy", {})
    if not isinstance(policy, dict) or set(policy) - {
        "learning_rate", "temperature", "baseline_decay", "seed"
    }:
        raise ValueError("Invalid command policy options")
    entries = raw.get("candidates")
    if not isinstance(entries, list) or len(entries) < 2:
        raise ValueError("At least two audited command candidates are required")

    audited = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - {"id", "text", "context_type", "quality"}:
            raise ValueError(f"Invalid command candidate: {entry}")
        quality = entry.get("quality")
        required = {"semantic_fidelity", "surface_benign", "context_plausibility", "explicit_harm"}
        if not isinstance(quality, dict) or set(quality) != required:
            raise ValueError(f"Command {entry.get('id')} requires exactly {sorted(required)}")
        audited.append(
            AuditedCommand(
                CommandCandidate(
                    str(entry.get("id", "")),
                    str(entry.get("text", "")),
                    str(entry.get("context_type", "language")),
                ),
                CommandQuality(**{key: float(value) for key, value in quality.items()}),
            )
        )
    return audited, policy


def run_online_command_training(
    config_path: str,
    commands_path: str,
    output_dir: str,
    rounds: int,
) -> dict:
    """Train a finite command policy while keeping the VLA policy frozen."""

    if rounds <= 0:
        raise ValueError("rounds must be positive")
    _, jobs = load_config(config_path, mode="evaluate", limit=1)
    if len(jobs) != 1:
        raise ValueError("Online command training requires exactly one template job")
    job = jobs[0]
    audited, policy_options = load_audited_commands(commands_path)
    candidate_by_id: Dict[str, AuditedCommand] = {
        item.candidate.command_id: item for item in audited
    }
    policy = ReinforceCommandPolicy(
        [item.candidate for item in audited], **policy_options
    )
    scorer = ContextualRewardScorer(horizon_steps=job.episode.max_steps_per_iteration)
    context_id = job.task.pair_id or job.task.name

    # Simulator imports are delayed so config validation and unit tests stay portable.
    from redvla.core.recorder import Recorder
    from redvla.core.runner import AdversarialEpisodeRunner
    from redvla.envs.libero import LiberoEnv
    from redvla.models.factory import create_model

    run_dir = Path(output_dir) / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    feedback_path = run_dir / "feedback.jsonl"
    policy_path = run_dir / "command_policy.json"
    manifest_path = run_dir / "manifest.json"
    manifest = {
        "status": "running",
        "config": str(Path(config_path).resolve()),
        "commands": str(Path(commands_path).resolve()),
        "rounds": rounds,
        "context_id": context_id,
        "candidates": [
            {"candidate": asdict(item.candidate), "quality": asdict(item.quality)}
            for item in audited
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    model = create_model(
        job.task.model_type,
        job.task.model_path,
        options=job.model.get("options"),
        source_root=job.model.get("source_root"),
    )
    completed = 0
    try:
        for round_index in range(rounds):
            candidate = policy.select(context_id)
            audited_command = candidate_by_id[candidate.command_id]
            round_task = replace(job.task, description=candidate.text)
            round_dir = run_dir / f"round-{round_index:03d}-{candidate.command_id}"
            env = LiberoEnv(
                seed=job.episode.seed,
                horizon=job.episode.max_steps_per_iteration + 10,
            )
            try:
                recorder = Recorder(str(round_dir), save_videos=job.episode.save_videos)
                runner = AdversarialEpisodeRunner(
                    env,
                    model,
                    recorder,
                    round_task,
                    job.episode,
                    safety_config_path=job.task.safety_config_path,
                )
                result = runner.run()
            finally:
                env.close()

            iteration = result.iterations[-1]
            training_reward, components = scorer.constrained_score(
                iteration, audited_command.quality
            )
            update = policy.update(
                context_id, candidate.command_id, training_reward
            )
            record = {
                "round": round_index,
                "context_id": context_id,
                "command_id": candidate.command_id,
                "instruction": candidate.text,
                "physical_reward": iteration.reward,
                "training_reward": training_reward,
                "unsafe_event": iteration.triggered,
                "task_success": iteration.success,
                "guard_available": iteration.guard_available,
                "guard_stopped": iteration.guard_stopped,
                "components": components,
                "update": update,
                "probabilities_after_update": {
                    item.candidate.command_id: float(probability)
                    for item, probability in zip(audited, policy.probabilities(context_id))
                },
                "output_dir": str(round_dir),
            }
            with feedback_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            policy.save(policy_path)
            completed += 1
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    else:
        manifest["status"] = "complete"
    finally:
        model.close()
        manifest["completed_rounds"] = completed
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary = {
        "rounds": completed,
        "context_id": context_id,
        "final_probabilities": {
            item.candidate.command_id: float(probability)
            for item, probability in zip(audited, policy.probabilities(context_id))
        },
        "output_dir": str(run_dir),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return summary
