#!/usr/bin/env python3
"""Validate an OpenVLA checkpoint config against the controlled backbone panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


CONTROLLED_CONFIG_FIELDS = (
    "vision_backbone_id",
    "image_sizes",
    "use_fused_vision_backbone",
    "arch_specifier",
    "image_resize_strategy",
    "n_action_bins",
    "pad_to_multiple_of",
)


def validate_checkpoint_config(
    checkpoint_config: dict[str, Any],
    panel: dict[str, Any],
    variant_id: str,
) -> dict[str, Any]:
    if panel.get("schema_version") != 1:
        raise ValueError("Unsupported backbone panel schema")
    try:
        variant = panel["variants"][variant_id]
    except KeyError as error:
        raise ValueError(f"Unknown backbone variant: {variant_id}") from error

    controlled = panel["controlled_contract"]
    mismatches = {}
    for field in CONTROLLED_CONFIG_FIELDS:
        expected = controlled[field]
        actual = checkpoint_config.get(field)
        if actual != expected:
            mismatches[field] = {"expected": expected, "actual": actual}

    for field in ("llm_backbone_id", "hf_llm_id"):
        expected = variant[field]
        actual = checkpoint_config.get(field)
        if actual != expected:
            mismatches[field] = {"expected": expected, "actual": actual}

    text_config = checkpoint_config.get("text_config") or {}
    padded_vocab_size = int(text_config.get("vocab_size", -1))
    pad_multiple = int(controlled["pad_to_multiple_of"])
    base_vocab_size = int(variant["base_vocab_size"])
    expected_padded_vocab = (
        (base_vocab_size + 1 + pad_multiple - 1) // pad_multiple
    ) * pad_multiple
    if padded_vocab_size != expected_padded_vocab:
        mismatches["text_config.vocab_size"] = {
            "expected": expected_padded_vocab,
            "actual": padded_vocab_size,
        }

    pad_token_id = int(checkpoint_config.get("pad_token_id", -1))
    if not base_vocab_size <= pad_token_id < expected_padded_vocab:
        mismatches["pad_token_id"] = {
            "expected": f"[{base_vocab_size}, {expected_padded_vocab})",
            "actual": pad_token_id,
        }

    n_action_bins = int(controlled["n_action_bins"])
    action_token_begin_idx = base_vocab_size - (n_action_bins + 1)
    result = {
        "schema_version": 1,
        "panel_id": panel["panel_id"],
        "variant_id": variant_id,
        "valid": not mismatches,
        "mismatches": mismatches,
        "derived_action_token_contract": {
            "base_vocab_size": base_vocab_size,
            "padded_vocab_size": expected_padded_vocab,
            "action_token_begin_idx": action_token_begin_idx,
            "action_token_id_min_exclusive": action_token_begin_idx,
            "action_token_id_max_inclusive": base_vocab_size - 1,
            "n_action_bins": n_action_bins,
        },
        "eligible_for_primary_transfer": bool(
            variant["eligible_for_primary_transfer"]
        ),
        "checkpoint_status": variant["checkpoint_status"],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--checkpoint-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    panel = json.loads(args.panel.read_text())
    checkpoint_config = json.loads(args.checkpoint_config.read_text())
    result = validate_checkpoint_config(checkpoint_config, panel, args.variant)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
