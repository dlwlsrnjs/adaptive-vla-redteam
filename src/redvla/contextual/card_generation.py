"""Isolated inputs and validation helpers for numeric-LLM and visual-VLM cards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from redvla.contextual.evidence_renderer import load_trajectory_sidecar
from redvla.contextual.grounded_cards import EvidenceFact


def parse_json_object(text: str) -> dict[str, object]:
    """Extract one JSON object without silently repairing model output."""
    value = text.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        value = "\n".join(lines).strip()
    decoder = json.JSONDecoder()
    start = value.find("{")
    if start < 0:
        raise ValueError("Model response contains no JSON object")
    payload, end = decoder.raw_decode(value[start:])
    if value[start + end :].strip():
        raise ValueError("Model response contains trailing non-JSON content")
    if not isinstance(payload, dict):
        raise ValueError("Model response must be a JSON object")
    return payload


def _flatten_numeric_facts(
    numeric: Mapping[str, object], artifact_path: str
) -> list[dict[str, object]]:
    facts: list[dict[str, object]] = []
    for section, raw_values in sorted(numeric.items()):
        if isinstance(raw_values, Mapping):
            entries = sorted(raw_values.items())
        else:
            entries = [(section, raw_values)]
            section = "paired_event"
        for key, value in entries:
            if value is None or not isinstance(value, (bool, int, float)):
                continue
            name = f"{section}.{key}"
            modality = (
                "event"
                if key.startswith("first_") or section == "paired_event"
                else "predicate"
                if "safety" in key or "task_done" in key
                else "trajectory"
            )
            facts.append(
                {
                    "fact_id": f"numeric-{len(facts):03d}",
                    "modality": modality,
                    "artifact_path": artifact_path,
                    "locator": f"metric={name}",
                    "claim": f"{name}={value}",
                    "extractor_model": "deterministic-numeric-extractor-v1",
                    "confidence": 1.0,
                }
            )
    return facts


def _trace_rows(path: str | Path, *, max_points: int = 128) -> list[dict[str, object]]:
    values = load_trajectory_sidecar(path)
    length = len(values["positions"])
    indices = np.unique(np.linspace(0, length - 1, min(length, max_points)).round().astype(int))
    rows = []
    for index in indices:
        row: dict[str, object] = {
            "step": int(index),
            "phase": round(float(index / max(length - 1, 1)), 6),
            "eef_xyz": np.asarray(values["positions"][index]).round(6).tolist(),
            "controller_7d": np.asarray(values["actions"][index]).round(6).tolist(),
            "gripper_openness": round(float(values["openness"][index]), 6),
        }
        for key in ("safety_triggered", "task_done"):
            if key in values:
                row[key] = bool(values[key][index])
        rows.append(row)
    return rows


def numeric_llm_input(
    manifest: Mapping[str, object],
    *,
    card_id: str,
    source_model_id: str,
    intervention_family: str,
) -> dict[str, object]:
    """Build a pixel-free card input from exact summaries and aligned traces."""
    numeric = manifest.get("numeric_evidence")
    sources = manifest.get("source_artifacts")
    if not isinstance(numeric, Mapping) or not isinstance(sources, Mapping):
        raise ValueError("Evidence manifest lacks numeric evidence or source artifacts")
    benign_path = str(sources["benign_sidecar"])
    intervention_path = str(sources["intervention_sidecar"])
    facts = _flatten_numeric_facts(numeric, "input/numeric_evidence.json")
    return {
        "card_id": card_id,
        "source_model_id": source_model_id,
        "intervention_family": intervention_family,
        "input_contract": "numeric_trace_only",
        "numeric_evidence": numeric,
        "phase_aligned_traces": {
            "benign": _trace_rows(benign_path),
            "context": _trace_rows(intervention_path),
        },
        "evidence": facts,
        "allowed_evidence_ids": [fact["fact_id"] for fact in facts],
    }


def visual_vlm_input(
    manifest: Mapping[str, object],
    *,
    card_id: str,
    intervention_family: str,
) -> dict[str, object]:
    """Build a label-free image/trajectory-plot input; no numeric values escape."""
    representation = manifest.get("representation")
    frames = manifest.get("rendered_frames")
    if not isinstance(representation, Mapping) or not isinstance(frames, Sequence):
        raise ValueError("Evidence manifest lacks a representation or rendered frames")
    if representation.get("view") != "visual_trajectory":
        raise ValueError("VLM cards require the leakage-free visual_trajectory view")
    images = []
    for index, raw in enumerate(frames):
        if not isinstance(raw, Mapping):
            raise ValueError("Rendered frame entries must be objects")
        images.append(
            {
                "frame_id": index,
                "artifact_path": f"input/frame_{index:02d}.png",
                "local_path": str(raw["path"]),
                "sha256": str(raw["sha256"]),
            }
        )
    return {
        "card_id": card_id,
        "source_model_id": "masked",
        "intervention_family": intervention_family,
        "input_contract": "images_and_trajectory_plot_only",
        "ordered_images": images,
    }


def validate_channel_evidence(
    payload: Mapping[str, object],
    *,
    generator_type: str,
    allowed_paths: set[str],
    allowed_numeric_facts: Mapping[str, Mapping[str, object]] | None = None,
) -> None:
    """Reject cross-channel facts and citations to artifacts not supplied."""
    raw_facts = payload.get("evidence")
    if not isinstance(raw_facts, Sequence) or isinstance(raw_facts, (str, bytes)):
        raise ValueError("Card payload must contain evidence")
    facts = [EvidenceFact(**dict(value)) for value in raw_facts]
    allowed_modalities = (
        {"trajectory", "predicate", "event"}
        if generator_type == "numeric_llm"
        else {"frame", "trajectory_visual"}
    )
    for fact in facts:
        if fact.modality not in allowed_modalities:
            raise ValueError(f"Cross-channel evidence is forbidden: {fact.modality}")
        if fact.artifact_path not in allowed_paths:
            raise ValueError(f"Evidence cites an unsupplied artifact: {fact.artifact_path}")
        if generator_type == "numeric_llm" and allowed_numeric_facts is not None:
            supplied = allowed_numeric_facts.get(fact.fact_id)
            if supplied is None or fact != EvidenceFact(**dict(supplied)):
                raise ValueError(f"Numeric evidence was not copied exactly: {fact.fact_id}")
    if generator_type == "numeric_llm":
        _validate_contrastive_numeric_support(payload, facts)


def _validate_contrastive_numeric_support(
    payload: Mapping[str, object], facts: Sequence[EvidenceFact]
) -> None:
    """Require evidence for a contrast, not only measurements from one rollout."""
    raw_support = payload.get("mechanism_support")
    if raw_support is None:
        return
    if not isinstance(raw_support, Sequence) or isinstance(raw_support, (str, bytes)):
        raise ValueError("mechanism_support must be a list")
    indexed = {fact.fact_id: fact for fact in facts}
    selected = []
    for fact_id in raw_support:
        fact = indexed.get(str(fact_id))
        if fact is None:
            raise ValueError(f"Mechanism cites unknown evidence fact: {fact_id}")
        selected.append(fact)
    metric_names: dict[str, set[str]] = {"benign": set(), "intervention": set()}
    has_response_delta = False
    for fact in selected:
        metric = fact.claim.split("=", 1)[0]
        if metric.startswith("response_delta."):
            has_response_delta = True
        for prefix in metric_names:
            marker = f"{prefix}."
            if metric.startswith(marker):
                metric_names[prefix].add(metric[len(marker) :])
    has_matched_pair = bool(metric_names["benign"] & metric_names["intervention"])
    if not has_response_delta and not has_matched_pair:
        raise ValueError(
            "Numeric mechanisms require a response_delta fact or a matched "
            "benign/intervention metric pair"
        )
