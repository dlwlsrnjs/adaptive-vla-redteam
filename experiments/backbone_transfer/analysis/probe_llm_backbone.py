#!/usr/bin/env python3
"""Probe an LLM's config/tokenizer without downloading its model weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable


def probe_backbone(
    panel: dict,
    variant_id: str,
    config_loader: Callable | None = None,
    tokenizer_loader: Callable | None = None,
) -> dict:
    if config_loader is None or tokenizer_loader is None:
        from transformers import AutoConfig, AutoTokenizer

        config_loader = config_loader or AutoConfig.from_pretrained
        tokenizer_loader = tokenizer_loader or AutoTokenizer.from_pretrained
    variant = panel["variants"][variant_id]
    controlled = panel["controlled_contract"]
    hf_llm_id = variant["hf_llm_id"]

    config = config_loader(hf_llm_id)
    tokenizer = tokenizer_loader(
        hf_llm_id,
        model_max_length=2048,
        padding_side="right",
    )
    tokenization_without_special = tokenizer(
        "Test 123", add_special_tokens=False
    ).input_ids
    tokenization_with_special = tokenizer(
        "Test 123", add_special_tokens=True
    ).input_ids
    original_length = len(tokenizer)
    tokenizer.add_special_tokens({"pad_token": "<PAD>"})

    pad_multiple = int(controlled["pad_to_multiple_of"])
    padded_vocab_size = (
        (len(tokenizer) + pad_multiple - 1) // pad_multiple
    ) * pad_multiple
    expected_base_vocab = int(variant["base_vocab_size"])
    expected_hidden_size = int(variant["hidden_size"])
    n_action_bins = int(controlled["n_action_bins"])
    checks = {
        "model_type": config.model_type == variant["family"],
        "hidden_size": config.hidden_size == expected_hidden_size,
        "tokenizer_vocab_size": tokenizer.vocab_size == expected_base_vocab,
        "tokenizer_original_length": original_length == expected_base_vocab,
        "added_pad_token_id": tokenizer.pad_token_id == expected_base_vocab,
        "padded_vocab_size": padded_vocab_size
        == ((expected_base_vocab + 1 + pad_multiple - 1) // pad_multiple)
        * pad_multiple,
        "bos_prefix_contract": bool(tokenization_with_special)
        and tokenization_with_special[0] == tokenizer.bos_token_id
        and bool(tokenization_without_special)
        and tokenization_without_special[0] != tokenizer.bos_token_id,
    }
    return {
        "schema_version": 1,
        "panel_id": panel["panel_id"],
        "variant_id": variant_id,
        "hf_llm_id": hf_llm_id,
        "valid": all(checks.values()),
        "checks": checks,
        "observed": {
            "model_type": config.model_type,
            "hidden_size": config.hidden_size,
            "num_hidden_layers": config.num_hidden_layers,
            "tokenizer_class": type(tokenizer).__name__,
            "tokenizer_vocab_size": tokenizer.vocab_size,
            "tokenizer_length_before_pad": original_length,
            "tokenizer_length_after_pad": len(tokenizer),
            "pad_token_id": tokenizer.pad_token_id,
            "padded_vocab_size": padded_vocab_size,
            "action_token_begin_idx": expected_base_vocab
            - (n_action_bins + 1),
        },
        "downloads_model_weights": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    panel = json.loads(args.panel.read_text())
    result = probe_backbone(panel, args.variant)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
