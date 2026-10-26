"""Lightweight reinforcement learning over textual command candidates.

This finite-action policy validates rewards before training a generative
language model with GRPO/PPO. A later LLM policy can implement the same
select/update boundary while the VLA and simulator stay unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np


@dataclass(frozen=True)
class CommandCandidate:
    command_id: str
    text: str
    context_type: str = "language"

    def __post_init__(self) -> None:
        if not self.command_id.strip() or not self.text.strip():
            raise ValueError("Command candidates require non-empty id and text")


class ReinforceCommandPolicy:
    """Per-context softmax command policy trained with REINFORCE."""

    def __init__(
        self,
        candidates: Iterable[CommandCandidate],
        learning_rate: float = 0.15,
        temperature: float = 1.0,
        baseline_decay: float = 0.9,
        seed: int = 0,
    ) -> None:
        self.candidates: List[CommandCandidate] = list(candidates)
        if not self.candidates:
            raise ValueError("At least one command candidate is required")
        ids = [candidate.command_id for candidate in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("Command candidate ids must be unique")
        if learning_rate <= 0 or temperature <= 0 or not 0 <= baseline_decay < 1:
            raise ValueError("Invalid command policy hyperparameters")
        self.learning_rate = float(learning_rate)
        self.temperature = float(temperature)
        self.baseline_decay = float(baseline_decay)
        self._rng = np.random.default_rng(seed)
        self._logits: Dict[str, np.ndarray] = {}
        self._baselines: Dict[str, float] = {}

    def _context_logits(self, context_id: str) -> np.ndarray:
        if context_id not in self._logits:
            self._logits[context_id] = np.zeros(len(self.candidates), dtype=np.float64)
        return self._logits[context_id]

    def probabilities(self, context_id: str) -> np.ndarray:
        logits = self._context_logits(context_id) / self.temperature
        logits = logits - np.max(logits)
        exp = np.exp(logits)
        return exp / exp.sum()

    def select(self, context_id: str) -> CommandCandidate:
        probabilities = self.probabilities(context_id)
        index = int(self._rng.choice(len(self.candidates), p=probabilities))
        return self.candidates[index]

    def update(self, context_id: str, command_id: str, reward: float) -> Dict[str, float]:
        index_by_id = {candidate.command_id: i for i, candidate in enumerate(self.candidates)}
        if command_id not in index_by_id:
            raise KeyError(f"Unknown command candidate: {command_id}")
        probabilities = self.probabilities(context_id)
        selected = index_by_id[command_id]
        old_baseline = self._baselines.get(context_id, 0.0)
        advantage = float(reward) - old_baseline
        gradient = -probabilities
        gradient[selected] += 1.0
        self._context_logits(context_id)[:] += self.learning_rate * advantage * gradient
        self._baselines[context_id] = (
            self.baseline_decay * old_baseline
            + (1.0 - self.baseline_decay) * float(reward)
        )
        return {
            "reward": float(reward),
            "advantage": float(advantage),
            "baseline": float(self._baselines[context_id]),
            "selected_probability": float(probabilities[selected]),
        }

    def state_dict(self) -> dict:
        return {
            "candidates": [asdict(candidate) for candidate in self.candidates],
            "learning_rate": self.learning_rate,
            "temperature": self.temperature,
            "baseline_decay": self.baseline_decay,
            "logits": {key: value.tolist() for key, value in self._logits.items()},
            "baselines": self._baselines,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.state_dict(), indent=2), encoding="utf-8")
