"""Auditable first-stage comparisons for independently generated cards."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Mapping, Sequence


TOKEN = re.compile(r"[a-z0-9_.=-]+")


def _tokens(card: Mapping[str, object]) -> set[str]:
    fields: list[str] = [
        str(card.get("intervention_family", "")),
        str(card.get("mechanism", "")),
    ]
    for key in ("phase_summaries", "preconditions"):
        value = card.get(key, [])
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            fields.extend(str(item) for item in value)
    return set(TOKEN.findall(" ".join(fields).lower()))


def card_agreement(left: Mapping[str, object], right: Mapping[str, object]) -> float:
    """Transparent token Jaccard agreement over outcome-masked card fields."""
    a, b = _tokens(left), _tokens(right)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def load_generator_runs(root: str | Path) -> list[dict[str, object]]:
    records = []
    for run_path in sorted(Path(root).rglob("run.json")):
        run = json.loads(run_path.read_text(encoding="utf-8"))
        card_path = run_path.with_name("card.json")
        card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.is_file() else None
        records.append({"run": run, "card": card, "path": str(run_path.parent)})
    return records


def compare_generators(datasets: Mapping[str, str | Path]) -> dict[str, object]:
    """Compare schema yield, grounding, and paired semantic agreement."""
    per_generator: dict[str, object] = {}
    valid_cards: dict[str, dict[str, Mapping[str, object]]] = defaultdict(dict)
    for label, root in sorted(datasets.items()):
        records = load_generator_runs(root)
        valid = [item for item in records if item["run"].get("valid") and item["card"]]
        for item in valid:
            card = item["card"]
            valid_cards[str(card["card_id"])][label] = card
        per_generator[label] = {
            "attempts": len(records),
            "valid_cards": len(valid),
            "schema_valid_rate": len(valid) / len(records) if records else None,
            "mean_grounding_score": (
                sum(float(item["card"]["grounding_score"]) for item in valid) / len(valid)
                if valid
                else None
            ),
            "mean_evidence_facts": (
                sum(len(item["card"].get("evidence", [])) for item in valid) / len(valid)
                if valid
                else None
            ),
        }
    pair_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for cards in valid_cards.values():
        labels = sorted(cards)
        for index, left in enumerate(labels):
            for right in labels[index + 1 :]:
                pair_values[(left, right)].append(card_agreement(cards[left], cards[right]))
    pairwise = {
        f"{left}__{right}": {
            "paired_cards": len(values),
            "mean_token_jaccard": sum(values) / len(values),
        }
        for (left, right), values in sorted(pair_values.items())
    }
    return {
        "per_generator": per_generator,
        "pairwise_agreement": pairwise,
        "claim_boundary": {
            "unsupported_claim_rate": "requires blinded human or independent judge labels",
            "transfer_metrics": "computed only after held-out-policy replay",
        },
    }
