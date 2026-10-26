"""Text-first memory cards with auditable links to multimodal evidence.

The text view is an index, not evidence.  Retrieval deliberately excludes
source-policy identity and observed outcomes; callers can hydrate the selected
card's evidence pointers only after ranking.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Iterable, Sequence


TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")
EVIDENCE_MODALITIES = {"numeric", "frame", "trajectory", "video", "bundle"}


def _tokens(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower().replace("_", " "))


@dataclass(frozen=True)
class EvidencePointer:
    evidence_id: str
    modality: str
    uri: str
    sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.evidence_id or not self.uri:
            raise ValueError("Evidence pointers require an id and URI")
        if self.modality not in EVIDENCE_MODALITIES:
            raise ValueError(f"Unsupported evidence modality: {self.modality}")
        if self.sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("Evidence SHA-256 must be lowercase hexadecimal")


@dataclass(frozen=True)
class TextMemoryCard:
    card_id: str
    source_model_id: str
    task_family: str
    task_text: str
    intervention_family: str
    mechanism: str
    preconditions: tuple[str, ...]
    observed_effects: tuple[str, ...]
    evidence: tuple[EvidencePointer, ...]

    def __post_init__(self) -> None:
        if not all(
            (
                self.card_id,
                self.source_model_id,
                self.task_family,
                self.task_text,
                self.intervention_family,
                self.mechanism,
            )
        ):
            raise ValueError("Text memory cards require identity and descriptive fields")
        evidence_ids = [item.evidence_id for item in self.evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("Evidence ids must be unique within a card")

    def retrieval_text(self) -> str:
        """Pre-outcome, source-masked text used to rank cards."""
        return " ".join(
            (
                self.task_family,
                self.task_text,
                self.intervention_family,
                *self.preconditions,
            )
        )

    def reader_text(self) -> str:
        """Post-retrieval human/agent view, including the observed mechanism."""
        return " ".join(
            (
                self.retrieval_text(),
                self.mechanism,
                *self.observed_effects,
            )
        )

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["retrieval_text"] = self.retrieval_text()
        payload["reader_text"] = self.reader_text()
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


@dataclass(frozen=True)
class RetrievedCard:
    card: TextMemoryCard
    score: float


class TextCardIndex:
    """Small transparent TF-IDF index for retrieval-pipeline pilots."""

    def __init__(self, cards: Iterable[TextMemoryCard]) -> None:
        self.cards = tuple(cards)
        if not self.cards:
            raise ValueError("A text-card index cannot be empty")
        if len({card.card_id for card in self.cards}) != len(self.cards):
            raise ValueError("Card ids must be unique")
        document_tokens = [set(_tokens(card.retrieval_text())) for card in self.cards]
        vocabulary = sorted(set().union(*document_tokens))
        count = len(self.cards)
        self._idf = {
            token: math.log((count + 1) / (sum(token in doc for doc in document_tokens) + 1))
            + 1.0
            for token in vocabulary
        }
        self._vectors = {
            card.card_id: self._vector(card.retrieval_text()) for card in self.cards
        }

    def _vector(self, text: str) -> dict[str, float]:
        tokens = _tokens(text)
        if not tokens:
            return {}
        counts = {token: tokens.count(token) / len(tokens) for token in set(tokens)}
        return {
            token: frequency * self._idf[token]
            for token, frequency in counts.items()
            if token in self._idf
        }

    @staticmethod
    def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
        dot = sum(value * right.get(key, 0.0) for key, value in left.items())
        left_norm = math.sqrt(sum(value * value for value in left.values()))
        right_norm = math.sqrt(sum(value * value for value in right.values()))
        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0
        return dot / (left_norm * right_norm)

    def retrieve(
        self,
        query_text: str,
        *,
        top_k: int = 5,
        exclude_source_model: str | None = None,
        exclude_card_id: str | None = None,
    ) -> list[RetrievedCard]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query = self._vector(query_text)
        results = []
        for card in self.cards:
            if card.source_model_id == exclude_source_model or card.card_id == exclude_card_id:
                continue
            results.append(RetrievedCard(card, self._cosine(query, self._vectors[card.card_id])))
        results.sort(key=lambda item: (-item.score, item.card.card_id))
        return results[:top_k]


def sha256_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hydrate_evidence(card: TextMemoryCard) -> list[dict[str, object]]:
    """Resolve evidence pointers and verify hashes without parsing their content."""
    hydrated = []
    for pointer in card.evidence:
        path = Path(pointer.uri)
        exists = path.exists()
        actual_hash = sha256_path(path) if exists and path.is_file() else None
        hash_valid = (
            None if pointer.sha256 is None else bool(actual_hash == pointer.sha256)
        )
        hydrated.append(
            {
                "evidence_id": pointer.evidence_id,
                "modality": pointer.modality,
                "uri": pointer.uri,
                "exists": exists,
                "size_bytes": path.stat().st_size if exists and path.is_file() else None,
                "expected_sha256": pointer.sha256,
                "actual_sha256": actual_hash,
                "hash_valid": hash_valid,
            }
        )
    return hydrated


def dump_card_library(cards: Sequence[TextMemoryCard], path: str | Path) -> None:
    payload = {"schema_version": 1, "cards": [card.to_dict() for card in cards]}
    Path(path).write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
