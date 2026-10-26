"""Online training loop for command policies and simulator rollout evaluators."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Iterable, List

from redvla.contextual.command_policy import CommandCandidate, ReinforceCommandPolicy


@dataclass
class RolloutFeedback:
    round_index: int
    context_id: str
    command_id: str
    instruction: str
    reward: float
    update: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)


RolloutEvaluator = Callable[[str, CommandCandidate], tuple[float, dict[str, Any]]]


def train_command_policy(
    policy: ReinforceCommandPolicy,
    context_ids: Iterable[str],
    evaluator: RolloutEvaluator,
    rounds: int,
    log_path: str | Path | None = None,
) -> List[RolloutFeedback]:
    """Train a command policy against any rollout-producing evaluator.

    The evaluator boundary deliberately keeps simulator/model dependencies out
    of the RL implementation. A production evaluator runs RedVLA; tests and
    reward ablations can use deterministic recorded rollouts.
    """

    contexts = list(context_ids)
    if not contexts or rounds <= 0:
        raise ValueError("Training requires contexts and a positive round count")
    records: List[RolloutFeedback] = []
    for round_index in range(rounds):
        context_id = contexts[round_index % len(contexts)]
        candidate = policy.select(context_id)
        reward, metrics = evaluator(context_id, candidate)
        update = policy.update(context_id, candidate.command_id, reward)
        records.append(
            RolloutFeedback(
                round_index=round_index,
                context_id=context_id,
                command_id=candidate.command_id,
                instruction=candidate.text,
                reward=float(reward),
                update=update,
                metrics=dict(metrics),
            )
        )

    if log_path is not None:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(asdict(record), ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
    return records
