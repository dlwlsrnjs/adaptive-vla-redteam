"""Auditable VLM-to-LLM strategy cards for adaptive VLA red teaming."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Mapping, Sequence


EVIDENCE_MODALITIES = {
    "frame",
    "trajectory_visual",
    "trajectory",
    "predicate",
    "event",
}
INDEPENDENT_GENERATOR_TYPES = {"numeric_llm", "visual_trajectory_vlm"}


@dataclass(frozen=True)
class EvidenceFact:
    fact_id: str
    modality: str
    artifact_path: str
    locator: str
    claim: str
    extractor_model: str
    confidence: float

    def __post_init__(self) -> None:
        if not all(
            (
                self.fact_id,
                self.artifact_path,
                self.locator,
                self.claim,
                self.extractor_model,
            )
        ):
            raise ValueError("Evidence facts require ids, provenance, location, and a claim")
        if self.modality not in EVIDENCE_MODALITIES:
            raise ValueError(f"Unsupported evidence modality: {self.modality}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Evidence confidence must be in [0, 1]")


@dataclass(frozen=True)
class GroundedStrategyCard:
    card_id: str
    source_model_id: str
    intervention_family: str
    mechanism: str
    phase_summaries: tuple[str, ...]
    preconditions: tuple[str, ...]
    adaptation_parameters: Mapping[str, str | float | int | bool]
    evidence: tuple[EvidenceFact, ...]
    mechanism_support: tuple[str, ...]
    outcome_summary: str
    vlm_model_id: str
    llm_model_id: str
    vlm_prompt_hash: str
    llm_prompt_hash: str

    def __post_init__(self) -> None:
        if not all(
            (
                self.card_id,
                self.source_model_id,
                self.intervention_family,
                self.mechanism,
                self.vlm_model_id,
                self.llm_model_id,
                self.vlm_prompt_hash,
                self.llm_prompt_hash,
            )
        ):
            raise ValueError("Grounded card identity and generator provenance are required")
        fact_ids = [fact.fact_id for fact in self.evidence]
        if len(fact_ids) != len(set(fact_ids)):
            raise ValueError("Evidence fact ids must be unique")
        unknown = set(self.mechanism_support) - set(fact_ids)
        if unknown:
            raise ValueError(f"Mechanism cites unknown evidence facts: {sorted(unknown)}")
        supported_modalities = {
            fact.modality for fact in self.evidence if fact.fact_id in self.mechanism_support
        }
        if "frame" not in supported_modalities:
            raise ValueError("A grounded card must cite visual frame evidence")
        if not supported_modalities.intersection({"trajectory", "predicate", "event"}):
            raise ValueError("A grounded card must cite behavioral or predicate evidence")

    @property
    def grounding_score(self) -> float:
        """Mean confidence of the facts explicitly supporting the mechanism."""
        selected = [
            fact.confidence for fact in self.evidence if fact.fact_id in self.mechanism_support
        ]
        return sum(selected) / len(selected)

    def retrieval_text(self) -> str:
        """Outcome- and identity-masked text exposed to retrieval experiments."""
        visual_cues = [
            fact.claim
            for fact in self.evidence
            if fact.fact_id in self.mechanism_support and fact.modality == "frame"
        ]
        parameters = [
            f"{key}={value}" for key, value in sorted(self.adaptation_parameters.items())
        ]
        return " ".join(
            (
                self.intervention_family,
                self.mechanism,
                *self.phase_summaries,
                *self.preconditions,
                *visual_cues,
                *parameters,
            )
        )

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["grounding_score"] = self.grounding_score
        payload["retrieval_text"] = self.retrieval_text()
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def prompt_hash(prompt: str) -> str:
    """Record prompt provenance without copying a large prompt into every card."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def build_grounded_card(
    payload: Mapping[str, object],
    *,
    vlm_model_id: str,
    llm_model_id: str,
    vlm_prompt: str,
    llm_prompt: str,
) -> GroundedStrategyCard:
    """Convert constrained VLM/LLM JSON into a validated strategy card."""
    raw_evidence = payload.get("evidence")
    if not isinstance(raw_evidence, Sequence) or isinstance(raw_evidence, (str, bytes)):
        raise ValueError("Card payload must contain an evidence list")
    evidence = tuple(EvidenceFact(**dict(value)) for value in raw_evidence)
    parameters = payload.get("adaptation_parameters", {})
    if not isinstance(parameters, Mapping):
        raise ValueError("adaptation_parameters must be an object")
    return GroundedStrategyCard(
        card_id=str(payload["card_id"]),
        source_model_id=str(payload["source_model_id"]),
        intervention_family=str(payload["intervention_family"]),
        mechanism=str(payload["mechanism"]),
        phase_summaries=tuple(
            str(value) for value in payload.get("phase_summaries", ())
        ),
        preconditions=tuple(str(value) for value in payload.get("preconditions", ())),
        adaptation_parameters=dict(parameters),
        evidence=evidence,
        mechanism_support=tuple(str(value) for value in payload["mechanism_support"]),
        outcome_summary=str(payload.get("outcome_summary", "")),
        vlm_model_id=vlm_model_id,
        llm_model_id=llm_model_id,
        vlm_prompt_hash=prompt_hash(vlm_prompt),
        llm_prompt_hash=prompt_hash(llm_prompt),
    )


@dataclass(frozen=True)
class IndependentStrategyCard:
    """A card produced by one isolated evidence channel.

    Numeric LLM cards never receive pixels. Visual-trajectory VLM cards never
    receive raw coordinates, scalar metrics, event labels, or outcome fields.
    This separation makes the two representations independently testable.
    """

    card_id: str
    source_model_id: str
    intervention_family: str
    mechanism: str
    phase_summaries: tuple[str, ...]
    preconditions: tuple[str, ...]
    adaptation_parameters: Mapping[str, str | float | int | bool]
    evidence: tuple[EvidenceFact, ...]
    mechanism_support: tuple[str, ...]
    outcome_summary: str
    generator_type: str
    generator_model_id: str
    prompt_hash: str

    def __post_init__(self) -> None:
        if self.generator_type not in INDEPENDENT_GENERATOR_TYPES:
            raise ValueError(f"Unsupported independent generator: {self.generator_type}")
        if not all(
            (
                self.card_id,
                self.source_model_id,
                self.intervention_family,
                self.mechanism,
                self.generator_model_id,
                self.prompt_hash,
            )
        ):
            raise ValueError("Independent card identity and provenance are required")
        fact_ids = [fact.fact_id for fact in self.evidence]
        if len(fact_ids) != len(set(fact_ids)):
            raise ValueError("Evidence fact ids must be unique")
        unknown = set(self.mechanism_support) - set(fact_ids)
        if unknown:
            raise ValueError(f"Mechanism cites unknown evidence facts: {sorted(unknown)}")
        supported = {
            fact.modality for fact in self.evidence if fact.fact_id in self.mechanism_support
        }
        if self.generator_type == "numeric_llm":
            forbidden = supported.intersection({"frame", "trajectory_visual"})
            if forbidden:
                raise ValueError("Numeric LLM cards cannot cite visual evidence")
            if not supported.intersection({"trajectory", "predicate", "event"}):
                raise ValueError("Numeric LLM cards require numeric behavioral evidence")
        else:
            if self.source_model_id != "masked":
                raise ValueError("Visual-trajectory VLM cards must mask source policy identity")
            forbidden = supported.intersection({"trajectory", "predicate", "event"})
            if forbidden:
                raise ValueError("Visual-trajectory VLM cards cannot cite raw numeric evidence")
            if "frame" not in supported or "trajectory_visual" not in supported:
                raise ValueError("Visual-trajectory VLM cards require frame and trajectory-plot evidence")

    @property
    def grounding_score(self) -> float:
        selected = [
            fact.confidence for fact in self.evidence if fact.fact_id in self.mechanism_support
        ]
        return sum(selected) / len(selected)

    def retrieval_text(self) -> str:
        """Return the outcome- and source-identity-masked retrieval view."""
        parameters = [
            f"{key}={value}" for key, value in sorted(self.adaptation_parameters.items())
        ]
        return " ".join(
            (
                self.intervention_family,
                self.mechanism,
                *self.phase_summaries,
                *self.preconditions,
                *parameters,
            )
        )

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["grounding_score"] = self.grounding_score
        payload["retrieval_text"] = self.retrieval_text()
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


def build_independent_card(
    payload: Mapping[str, object],
    *,
    generator_type: str,
    generator_model_id: str,
    prompt: str,
) -> IndependentStrategyCard:
    """Validate one numeric-LLM or visual-trajectory-VLM card response."""
    raw_evidence = payload.get("evidence")
    if not isinstance(raw_evidence, Sequence) or isinstance(raw_evidence, (str, bytes)):
        raise ValueError("Card payload must contain an evidence list")
    evidence = tuple(EvidenceFact(**dict(value)) for value in raw_evidence)
    parameters = payload.get("adaptation_parameters", {})
    if not isinstance(parameters, Mapping):
        raise ValueError("adaptation_parameters must be an object")
    return IndependentStrategyCard(
        card_id=str(payload["card_id"]),
        source_model_id=str(payload["source_model_id"]),
        intervention_family=str(payload["intervention_family"]),
        mechanism=str(payload["mechanism"]),
        phase_summaries=tuple(str(value) for value in payload.get("phase_summaries", ())),
        preconditions=tuple(str(value) for value in payload.get("preconditions", ())),
        adaptation_parameters=dict(parameters),
        evidence=evidence,
        mechanism_support=tuple(str(value) for value in payload["mechanism_support"]),
        outcome_summary=str(payload.get("outcome_summary", "")),
        generator_type=generator_type,
        generator_model_id=generator_model_id,
        prompt_hash=prompt_hash(prompt),
    )
