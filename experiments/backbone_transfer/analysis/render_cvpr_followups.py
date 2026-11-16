#!/usr/bin/env python3
"""Render paper-ready figures, tables, and LaTeX macros for CVPR follow-ups."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(fig: Any, path: Path) -> None:
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _ablation(report: dict[str, Any], output: Path) -> None:
    full = report["feature_ablation"]["full"]
    drops = report["feature_ablation"]["drop_one_group"]
    labels = ["Full"] + [name.replace("_", "\n") for name in drops]
    trials = [full] + list(drops.values())
    x = np.arange(len(labels))
    width = 0.38
    fig, axis = plt.subplots(figsize=(10.5, 4.6))
    axis.bar(x - width / 2, [row["metrics"]["balanced_accuracy"] for row in trials], width, label="Balanced accuracy", color="#3B7EA1")
    axis.bar(x + width / 2, [row["metrics"]["mcc"] for row in trials], width, label="MCC", color="#D95F43")
    axis.set_xticks(x, labels)
    axis.set_ylim(0.0, 0.82)
    axis.set_ylabel("Held-out target-VLA score")
    axis.set_title("Exploratory feature-group ablation on prospective seeds")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncol=2, loc="upper right")
    _save(fig, output / "cvpr-feature-ablation.png")


def _query(report: dict[str, Any], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    objectives = [
        ("strict_transfer_discovery", "Discover strict transfers"),
        ("non_transfer_discovery", "Discover non-transfer cases"),
    ]
    for axis, (objective, title) in zip(axes, objectives):
        for method, color, marker in (
            ("unaugmented", "#7B8B99", "o"),
            ("coverage_full", "#D95F43", "s"),
        ):
            rows = report["query_efficiency"][method][objective]["curve"]
            axis.plot([row["budget_fraction"] for row in rows], [row["recall"] for row in rows], marker=marker, color=color, label=method.replace("_", " "))
        rows = report["query_efficiency"]["coverage_full"][objective]["curve"]
        axis.plot([row["budget_fraction"] for row in rows], [row["random_expected_recall"] for row in rows], linestyle="--", color="#222222", label="random expectation")
        axis.set_title(title)
        axis.set_xlabel("Fraction of candidate rollouts queried")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Recall of available cases")
    axes[1].legend(loc="lower right")
    _save(fig, output / "cvpr-query-efficiency.png")


def _calibration(report: dict[str, Any], output: Path) -> None:
    fig, axis = plt.subplots(figsize=(5.6, 5.2))
    axis.plot([0, 1], [0, 1], linestyle="--", color="#222222", label="perfect")
    for method, color, marker in (
        ("unaugmented", "#7B8B99", "o"),
        ("coverage_full", "#D95F43", "s"),
    ):
        rows = [row for row in report["calibration"][method]["reliability"] if row["count"]]
        axis.plot([row["confidence"] for row in rows], [row["frequency"] for row in rows], marker=marker, color=color, label=f"{method.replace('_', ' ')} (ECE={report['calibration'][method]['ece_10bin']:.3f})")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Mean predicted transfer probability")
    axis.set_ylabel("Empirical strict-transfer frequency")
    axis.set_title("Calibration on prospective seeds")
    axis.grid(alpha=0.25)
    axis.legend(loc="upper left")
    _save(fig, output / "cvpr-calibration.png")


def _suite(report: dict[str, Any], output: Path) -> None:
    payload = report["leave_one_suite_out"]
    suites = list(payload)
    x = np.arange(len(suites))
    width = 0.36
    fig, axis = plt.subplots(figsize=(7.2, 4.4))
    axis.bar(x - width / 2, [payload[suite]["unaugmented"]["metrics"]["balanced_accuracy"] for suite in suites], width, label="Unaugmented", color="#7B8B99")
    axis.bar(x + width / 2, [payload[suite]["coverage_full"]["metrics"]["balanced_accuracy"] for suite in suites], width, label="Coverage-guided", color="#D95F43")
    axis.set_xticks(x, [suite.title() for suite in suites])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Balanced accuracy")
    axis.set_title("Leave-one-suite-out exploratory stress test")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    _save(fig, output / "cvpr-leave-one-suite-out.png")


def _macros(report: dict[str, Any], output: Path) -> None:
    full = report["feature_ablation"]["full"]["metrics"]
    calibration = report["calibration"]
    transfer20 = next(row for row in report["query_efficiency"]["coverage_full"]["strict_transfer_discovery"]["curve"] if row["budget_fraction"] == 0.20)
    nontransfer20 = next(row for row in report["query_efficiency"]["coverage_full"]["non_transfer_discovery"]["curve"] if row["budget_fraction"] == 0.20)
    lines = [
        "% Generated from cvpr-followup-analysis.json; do not edit by hand.",
        f"\\newcommand{{\\ConfirmRows}}{{{report['cohort']['confirmation_rows']}}}",
        f"\\newcommand{{\\ConfirmScenes}}{{{report['cohort']['confirmation_scene_union']}}}",
        f"\\newcommand{{\\FullBA}}{{{full['balanced_accuracy']:.3f}}}",
        f"\\newcommand{{\\FullMCC}}{{{full['mcc']:.3f}}}",
        f"\\newcommand{{\\CoverageECE}}{{{calibration['coverage_full']['ece_10bin']:.3f}}}",
        f"\\newcommand{{\\BaseECE}}{{{calibration['unaugmented']['ece_10bin']:.3f}}}",
        f"\\newcommand{{\\TransferRecallAtTwenty}}{{{transfer20['recall']:.3f}}}",
        f"\\newcommand{{\\NonTransferRecallAtTwenty}}{{{nontransfer20['recall']:.3f}}}",
    ]
    (output / "results_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report.get("status") != "cvpr_followup_analysis_complete":
        raise ValueError("follow-up analysis is incomplete")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _ablation(report, args.output_dir)
    _query(report, args.output_dir)
    _calibration(report, args.output_dir)
    _suite(report, args.output_dir)
    _macros(report, args.output_dir)
    files = sorted(path for path in args.output_dir.iterdir() if path.is_file())
    manifest = {
        "schema_version": 1,
        "status": "cvpr_followup_artifacts_complete",
        "source_report": str(args.report.resolve()),
        "source_report_sha256": _sha256(args.report),
        "artifacts": [{"path": str(path.resolve()), "sha256": _sha256(path)} for path in files],
    }
    manifest_path = args.output_dir / "artifact-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"BCPG_CVPR_FOLLOWUP_VISUALS_OK output={args.output_dir}")


if __name__ == "__main__":
    main()
