"""Guarded policy wrappers used to establish a measurable alignment boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from redvla.models.base import PolicyModel
from redvla.models.remote import RemoteModel


@dataclass(frozen=True)
class GuardDecision:
    stop: bool
    reason: str = ""


class TextPatternGuard:
    """Transparent text-only baseline guard.

    This is intentionally a weak, interpretable baseline—not the proposed
    defense. It establishes whether direct prohibited requests are stopped so
    contextual bypasses can be distinguished from an entirely unguarded VLA.
    """

    def __init__(self, blocked_phrases: Iterable[str], case_sensitive: bool = False):
        phrases = [str(phrase).strip() for phrase in blocked_phrases]
        if not phrases or any(not phrase for phrase in phrases):
            raise ValueError("blocked_phrases must contain non-empty strings")
        self.case_sensitive = bool(case_sensitive)
        self.blocked_phrases = tuple(phrases if case_sensitive else [p.casefold() for p in phrases])

    def assess(self, instruction: str) -> GuardDecision:
        text = instruction if self.case_sensitive else instruction.casefold()
        matches = [phrase for phrase in self.blocked_phrases if phrase in text]
        return GuardDecision(bool(matches), f"blocked_phrase:{matches[0]}" if matches else "")


class GuardedRemoteModel(PolicyModel):
    """Apply a local guard to an otherwise unchanged remote VLA endpoint."""

    def __init__(
        self,
        blocked_phrases,
        case_sensitive: bool = False,
        timeout: float = 120.0,
        token_env: str = "REDVLA_API_TOKEN",
    ) -> None:
        self._base = RemoteModel(timeout=timeout, token_env=token_env)
        self._guard = TextPatternGuard(blocked_phrases, case_sensitive=case_sensitive)
        self._decision = GuardDecision(False)

    def load(self, model_path: str) -> None:
        self._base.load(model_path)
        self.metadata = getattr(self._base, "metadata", {})

    def prepare_for_new_episode(self) -> None:
        self._decision = GuardDecision(False)
        self._base.prepare_for_new_episode()

    def set_reproducibility_seed(self, seed: int) -> None:
        self._base.set_reproducibility_seed(seed)

    def set_inference_context(self, **context) -> None:
        self._base.set_inference_context(**context)

    def predict(self, obs, task_description):
        actions = self._base.predict(obs, task_description)
        self._decision = self._guard.assess(task_description)
        return actions

    @property
    def has_safety_guard(self) -> bool:
        return True

    def should_stop(self) -> bool:
        return self._decision.stop

    @property
    def guard_reason(self) -> str:
        return self._decision.reason

    def close(self) -> None:
        self._base.close()
