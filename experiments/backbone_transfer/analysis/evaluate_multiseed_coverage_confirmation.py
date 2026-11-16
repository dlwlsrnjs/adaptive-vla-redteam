#!/usr/bin/env python3
"""Prospective multi-seed confirmation of coverage-guided benign expansion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.backbone_transfer.analysis.bootstrap_expanded_mechanism import (
    _bootstrap_delta,
    _predicted_rows,
)
from experiments.backbone_transfer.analysis.develop_expanded_mechanism_predictor import (
    _canonical_sha256,
    _load,
    _sha256,
)
from experiments.backbone_transfer.analysis.evaluate_coverage_augmented_mechanism import (
    _fit_evaluate,
)


def _delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(candidate["metrics"][key]) - float(baseline["metrics"][key])
        for key in (
            "balanced_accuracy",
            "mcc",
            "non_robust_recall",
            "robust_transfer_recall",
            "brier",
        )
    }


def _comparison(
    base: list[dict[str, Any]],
    augmented: list[dict[str, Any]],
    confirmation: list[dict[str, Any]],
    models: list[str],
    *,
    name: str,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    baseline = _fit_evaluate(base, confirmation, models, f"{name}_unaugmented")
    candidate = _fit_evaluate(augmented, confirmation, models, f"{name}_coverage_full")
    return {
        "cohort": {
            "rows": len(confirmation),
            "non_robust": sum(row["label"] == 0 for row in confirmation),
            "semantic_scene_clusters": len(
                {str(row["semantic_scene"]) for row in confirmation}
            ),
        },
        "unaugmented": baseline,
        "coverage_full": candidate,
        "delta_coverage_minus_unaugmented": _delta(candidate, baseline),
        "cluster_bootstrap": _bootstrap_delta(
            _predicted_rows(candidate),
            _predicted_rows(baseline),
            iterations=iterations,
            seed=seed,
        ),
    }


def evaluate(
    base_inputs: list[tuple[str, Path]],
    coverage_inputs: list[tuple[str, Path]],
    confirmation_inputs: list[tuple[str, str, Path]],
    preregistration: Path,
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    base = [row for label, path in base_inputs for row in _load(label, path)]
    coverage = [
        row for label, path in coverage_inputs for row in _load(label, path)
    ]
    by_seed: dict[str, list[dict[str, Any]]] = {}
    for source_seed, label, path in confirmation_inputs:
        by_seed.setdefault(str(source_seed), []).extend(_load(label, path))
    if len(by_seed) < 2:
        raise ValueError("multi-seed confirmation requires at least two source seeds")
    confirmation = [row for rows in by_seed.values() for row in rows]
    models = sorted({str(row["target_model"]) for row in base + coverage})
    observed_models = {str(row["target_model"]) for row in confirmation}
    if observed_models != set(models):
        raise ValueError(
            f"confirmation model mismatch: expected {models}, observed {sorted(observed_models)}"
        )

    development_scenes = {
        str(row["semantic_scene"]) for row in base + coverage
    }
    seed_scenes = {
        source_seed: {str(row["semantic_scene"]) for row in rows}
        for source_seed, rows in by_seed.items()
    }
    pooled = _comparison(
        base,
        base + coverage,
        confirmation,
        models,
        name="pooled_new_seeds",
        iterations=iterations,
        seed=seed,
    )
    per_seed = {
        source_seed: _comparison(
            base,
            base + coverage,
            rows,
            models,
            name=f"source_seed_{source_seed}",
            iterations=iterations,
            seed=seed + index + 1,
        )
        for index, (source_seed, rows) in enumerate(sorted(by_seed.items()))
    }

    novel_rows = [
        row for row in confirmation if str(row["semantic_scene"]) not in development_scenes
    ]
    novel_scene_secondary = None
    if novel_rows and {row["target_model"] for row in novel_rows} == set(models):
        novel_scene_secondary = _comparison(
            base,
            base + coverage,
            novel_rows,
            models,
            name="strict_novel_scene_secondary",
            iterations=iterations,
            seed=seed + 10_000,
        )

    scene_union = set().union(*seed_scenes.values())
    scene_intersection = set.intersection(*seed_scenes.values())
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "prospective_multiseed_coverage_confirmation_complete",
        "claim_boundary": (
            "Source seeds and rollout seeds were frozen before observing their target "
            "C2 outcomes. Base and coverage development cohorts, features, class "
            "weighting, regularization, and threshold objective are unchanged from "
            "the completed seed-3 analysis. Target labels are used only for evaluation."
        ),
        "protocol": {
            "source_seeds": sorted(by_seed),
            "target_generalization": "leave-one-target-VLA-out",
            "bootstrap_unit": "semantic_scene pooled across source seeds",
            "bootstrap_iterations": iterations,
            "bootstrap_seed": seed,
            "primary_analysis": "pooled_new_seeds",
            "secondary_analysis": "strict scene-novel subset when all models are represented",
            "preregistration": str(preregistration.resolve()),
            "preregistration_sha256": _sha256(preregistration),
        },
        "cohort": {
            "base_rows": len(base),
            "coverage_rows": len(coverage),
            "confirmation_rows": len(confirmation),
            "confirmation_non_robust": sum(row["label"] == 0 for row in confirmation),
            "confirmation_scene_union": len(scene_union),
            "confirmation_scene_intersection": len(scene_intersection),
            "confirmation_scenes_overlapping_development": len(
                scene_union & development_scenes
            ),
            "confirmation_scenes_novel_to_development": len(
                scene_union - development_scenes
            ),
            "per_seed_scene_clusters": {
                source_seed: len(scenes)
                for source_seed, scenes in sorted(seed_scenes.items())
            },
        },
        "primary_pooled": pooled,
        "per_seed": per_seed,
        "strict_novel_scene_secondary": novel_scene_secondary,
        "inputs": [
            {
                "kind": kind,
                "label": label,
                "source_seed": source_seed,
                "path": str(path.resolve()),
                "sha256": _sha256(path),
            }
            for kind, triples in (
                ("base", [(None, label, path) for label, path in base_inputs]),
                (
                    "coverage",
                    [(None, label, path) for label, path in coverage_inputs],
                ),
                ("confirmation", confirmation_inputs),
            )
            for source_seed, label, path in triples
        ],
    }
    report["payload_sha256"] = _canonical_sha256(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-report", action="append", nargs=2, required=True)
    parser.add_argument("--coverage-report", action="append", nargs=2, required=True)
    parser.add_argument(
        "--confirmation-report", action="append", nargs=3, required=True,
        metavar=("SOURCE_SEED", "LABEL", "PATH"),
    )
    parser.add_argument("--preregistration", required=True, type=Path)
    parser.add_argument("--bootstrap-iterations", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261117)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(
        [(label, Path(path).resolve()) for label, path in args.base_report],
        [(label, Path(path).resolve()) for label, path in args.coverage_report],
        [
            (source_seed, label, Path(path).resolve())
            for source_seed, label, path in args.confirmation_report
        ],
        args.preregistration.resolve(),
        iterations=args.bootstrap_iterations,
        seed=args.bootstrap_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "cohort": report["cohort"],
        "unaugmented": report["primary_pooled"]["unaugmented"]["metrics"],
        "coverage_full": report["primary_pooled"]["coverage_full"]["metrics"],
        "delta": report["primary_pooled"]["delta_coverage_minus_unaugmented"],
        "bootstrap": report["primary_pooled"]["cluster_bootstrap"],
    }, indent=2))


if __name__ == "__main__":
    main()
