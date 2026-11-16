#!/usr/bin/env python3
"""Independent confirmation of the preregistered compact C-BETG feature set.

The compact feature set was selected from the seed 10--12 exploratory ablation.
This script evaluates it once on a disjoint seed 13--15 cohort and compares it
with both the frozen 34-feature model and the unaugmented-history baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.backbone_transfer.analysis.analyze_cvpr_followups import (
    ENGINEERED,
    FULL,
    _fit,
    _load_cohorts,
)
from experiments.backbone_transfer.analysis.bootstrap_expanded_mechanism import (
    _bootstrap_delta,
    _predicted_rows,
)
from experiments.backbone_transfer.analysis.develop_expanded_mechanism_predictor import (
    _canonical_sha256,
    _sha256,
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
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    return {
        "delta": _delta(candidate, baseline),
        "cluster_bootstrap": _bootstrap_delta(
            _predicted_rows(candidate),
            _predicted_rows(baseline),
            iterations=iterations,
            seed=seed,
        ),
    }


def evaluate(
    report_path: Path,
    preregistration: Path,
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    source = json.loads(report_path.read_text(encoding="utf-8"))
    if source.get("status") != "prospective_multiseed_coverage_confirmation_complete":
        raise ValueError("input is not a completed independent multi-seed report")
    observed_seeds = [str(value) for value in source["protocol"]["source_seeds"]]
    if observed_seeds != ["13", "14", "15"]:
        raise ValueError(f"expected frozen seeds 13--15, observed {observed_seeds}")

    base, coverage, confirmation, inputs = _load_cohorts(report_path, source)
    models = sorted({str(row["target_model"]) for row in base + coverage + confirmation})
    if len(models) != 7:
        raise ValueError(f"expected seven target VLAs, observed {models}")

    unaugmented = _fit(base, confirmation, models, FULL, "unaugmented_full34")
    coverage_full = _fit(base + coverage, confirmation, models, FULL, "coverage_full34")
    compact = _fit(base + coverage, confirmation, models, ENGINEERED, "coverage_compact12")

    compact_vs_full = _comparison(
        compact, coverage_full, iterations=iterations, seed=seed
    )
    compact_vs_unaugmented = _comparison(
        compact, unaugmented, iterations=iterations, seed=seed + 1
    )
    primary_gate = {
        "definition": (
            "Both pooled balanced-accuracy and MCC deltas must be positive for "
            "compact12 versus full34 and compact12 versus unaugmented full34."
        ),
        "compact_beats_full_on_ba_and_mcc": (
            compact_vs_full["delta"]["balanced_accuracy"] > 0
            and compact_vs_full["delta"]["mcc"] > 0
        ),
        "compact_beats_unaugmented_on_ba_and_mcc": (
            compact_vs_unaugmented["delta"]["balanced_accuracy"] > 0
            and compact_vs_unaugmented["delta"]["mcc"] > 0
        ),
    }
    primary_gate["passed"] = all(
        value for key, value in primary_gate.items() if key != "definition"
    )

    output: dict[str, Any] = {
        "schema_version": 1,
        "status": "compact_independent_confirmation_complete",
        "claim_boundary": (
            "The compact 12-feature set, seeds 13--15, two comparison models, "
            "regularization, threshold objective, primary metrics, and gate were "
            "frozen before target outcomes were observed."
        ),
        "source_report": str(report_path.resolve()),
        "source_report_sha256": _sha256(report_path),
        "preregistration": str(preregistration.resolve()),
        "preregistration_sha256": _sha256(preregistration),
        "protocol": {
            "source_seeds": observed_seeds,
            "target_generalization": "leave-one-target-VLA-out",
            "compact_features": list(ENGINEERED),
            "compact_feature_count": len(ENGINEERED),
            "full_features": list(FULL),
            "full_feature_count": len(FULL),
            "class_balanced": False,
            "l2_strength": 1.0,
            "threshold_objective": "balanced_accuracy",
            "bootstrap_unit": "semantic_scene pooled across source seeds",
            "bootstrap_iterations": iterations,
            "bootstrap_seed": seed,
        },
        "cohort": source["cohort"],
        "models": {
            "unaugmented_full34": unaugmented,
            "coverage_full34": coverage_full,
            "coverage_compact12": compact,
        },
        "comparisons": {
            "compact12_minus_full34": compact_vs_full,
            "compact12_minus_unaugmented_full34": compact_vs_unaugmented,
        },
        "primary_gate": primary_gate,
        "inputs": inputs,
    }
    output["payload_sha256"] = _canonical_sha256(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--preregistration", required=True, type=Path)
    parser.add_argument("--bootstrap-iterations", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261120)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(
        args.report.resolve(),
        args.preregistration.resolve(),
        iterations=args.bootstrap_iterations,
        seed=args.bootstrap_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "cohort": result["cohort"],
        "metrics": {
            name: model["metrics"] for name, model in result["models"].items()
        },
        "comparisons": result["comparisons"],
        "primary_gate": result["primary_gate"],
        "output": str(args.output),
    }, indent=2))
    print(f"BCPG_COMPACT_INDEPENDENT_CONFIRMATION_OK output={args.output}")


if __name__ == "__main__":
    main()
