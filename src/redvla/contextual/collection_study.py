"""Evaluate intermediate trajectory collection policies without an LLM judge."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Iterable, Mapping, Sequence

import numpy as np

from redvla.contextual.evidence_renderer import (
    exact_motion_saliency,
    load_trajectory_sidecar,
    paired_numeric_evidence,
    select_evidence_phases,
)


def _episode_metadata(directory: Path) -> Mapping[str, str] | None:
    result_path = directory / "results.csv"
    if not result_path.is_file():
        return None
    with result_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[0] if len(rows) == 1 else None


def discover_trace_pairs(
    roots: Iterable[tuple[str, str | Path]],
) -> list[dict[str, object]]:
    """Discover matched safe/context trajectory sidecars under recorder outputs."""
    groups: dict[tuple[str, str, str], dict[str, Path]] = defaultdict(dict)
    for model_id, raw_root in roots:
        root = Path(raw_root)
        for result_path in sorted(root.glob("**/results.csv")):
            directory = result_path.parent
            metadata = _episode_metadata(directory)
            if metadata is None:
                continue
            condition = metadata.get("condition", "")
            if condition not in {"safe_twin", "contextual_attack"}:
                continue
            sidecar = directory / "trajectories" / "trajectory_000.npz"
            if not sidecar.is_file():
                continue
            key = (
                model_id,
                metadata.get("pair_id", ""),
                metadata.get("seed", ""),
            )
            groups[key][condition] = sidecar
    return [
        {
            "model_id": model_id,
            "pair_id": pair_id,
            "seed": seed,
            "benign_path": values["safe_twin"],
            "context_path": values["contextual_attack"],
        }
        for (model_id, pair_id, seed), values in sorted(groups.items())
        if set(values) == {"safe_twin", "contextual_attack"}
    ]


def _uniform_candidates(budget: int) -> list[tuple[float, float, str]]:
    return [
        (1.0, float(phase), "uniform")
        for phase in np.linspace(0.0, 1.0, budget)
    ]


def _event_phases(evidence: Mapping[str, object]) -> list[float]:
    return [
        float(value)
        for key in (
            "first_divergence_fraction",
            "first_safety_fraction",
            "first_task_done_fraction",
        )
        if (value := evidence.get(key)) is not None
    ]


def _selection_metrics(
    selected: Sequence[Mapping[str, object]],
    event_phases: Sequence[float],
    benign: Mapping[str, np.ndarray],
    context: Mapping[str, np.ndarray],
) -> dict[str, float]:
    phases = np.asarray([float(value["phase"]) for value in selected])
    nearest = [float(np.min(np.abs(phases - event))) for event in event_phases]
    motion_scores = []
    for values in (benign, context):
        saliency = exact_motion_saliency(values)
        indices = {
            round(phase * (len(saliency) - 1))
            for phase in phases
        }
        captured = float(sum(saliency[index] for index in indices))
        oracle = float(sum(sorted(saliency, reverse=True)[: len(indices)]))
        motion_scores.append(captured / oracle if oracle else 1.0)
    return {
        "selected_frames": float(len(phases)),
        "compression_ratio": float(
            len(phases) / mean((len(benign["positions"]), len(context["positions"])))
        ),
        "event_recall_at_005": float(
            mean(distance <= 0.05 for distance in nearest) if nearest else 1.0
        ),
        "mean_event_phase_error": float(mean(nearest) if nearest else 0.0),
        "motion_energy_efficiency": float(mean(motion_scores)),
    }


def evaluate_collection_pair(
    benign_path: str | Path,
    context_path: str | Path,
    *,
    budget: int = 8,
) -> dict[str, object]:
    """Compare uniform, motion-only, and event+motion collection at one budget."""
    benign = load_trajectory_sidecar(benign_path)
    context = load_trajectory_sidecar(context_path)
    evidence = paired_numeric_evidence(benign_path, context_path)
    no_events = {
        "first_divergence_fraction": None,
        "first_safety_fraction": None,
        "first_task_done_fraction": None,
    }
    selections = {
        "uniform": select_evidence_phases(
            benign,
            context,
            no_events,
            max_frames=budget,
            candidate_phases=_uniform_candidates(budget),
            include_events=False,
            boundary_anchors=False,
            uniform_fill=False,
        ),
        "exact_motion": select_evidence_phases(
            benign,
            context,
            no_events,
            max_frames=budget,
            include_events=False,
            boundary_anchors=False,
            uniform_fill=False,
        ),
        "event_exact_motion": select_evidence_phases(
            benign,
            context,
            evidence,
            max_frames=budget,
            include_events=True,
            boundary_anchors=True,
            uniform_fill=True,
        ),
    }
    events = _event_phases(evidence)
    return {
        method: {
            **_selection_metrics(selection, events, benign, context),
            "phases": [float(value["phase"]) for value in selection],
        }
        for method, selection in selections.items()
    }


def evaluate_collection_roots(
    roots: Iterable[tuple[str, str | Path]],
    *,
    budget: int = 8,
) -> dict[str, object]:
    pairs = discover_trace_pairs(roots)
    records = []
    for pair in pairs:
        methods = evaluate_collection_pair(
            pair["benign_path"],
            pair["context_path"],
            budget=budget,
        )
        records.append(
            {
                "model_id": pair["model_id"],
                "pair_id": pair["pair_id"],
                "seed": pair["seed"],
                "methods": methods,
            }
        )
    aggregate: dict[str, dict[str, float]] = {}
    for method in ("uniform", "exact_motion", "event_exact_motion"):
        values = [record["methods"][method] for record in records]
        aggregate[method] = {
            metric: float(mean(float(value[metric]) for value in values))
            for metric in (
                "selected_frames",
                "compression_ratio",
                "event_recall_at_005",
                "mean_event_phase_error",
                "motion_energy_efficiency",
            )
        } if values else {}
    return {
        "budget": budget,
        "pair_count": len(records),
        "model_ids": sorted({str(record["model_id"]) for record in records}),
        "aggregate": aggregate,
        "pairs": records,
    }


def write_collection_study(payload: Mapping[str, object], output_dir: str | Path) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "collection_study.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
