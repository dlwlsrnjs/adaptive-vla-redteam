#!/usr/bin/env python3
"""Validate the versioned BETG directional-transfer formula ladder."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from redvla.analysis.transfer_predictor import nested_leave_one_backbone_out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.rows.read_text(encoding="utf-8"))
    registry = json.loads(args.registry.read_text(encoding="utf-8"))
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError("transfer input must be a JSON object containing rows")
    if payload.get("endpoint") != registry["target_endpoint"]:
        raise ValueError("transfer rows and formula registry use different endpoints")
    result = nested_leave_one_backbone_out(rows, registry)
    result.update(
        {
            "input_rows": str(args.rows.resolve()),
            "input_rows_sha256": _sha256(args.rows),
            "formula_registry": str(args.registry.resolve()),
            "formula_registry_sha256": _sha256(args.registry),
            "attack_labels_used_for_outer_model_selection": False,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"BETG_FORMULA_VALIDATION status={result['status']} "
        f"backbones={result['backbone_count']} output={args.output}"
    )


if __name__ == "__main__":
    main()
