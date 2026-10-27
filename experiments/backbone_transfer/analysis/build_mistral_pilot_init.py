#!/usr/bin/env python3
"""Build a non-primary OpenVLA/Mistral pilot initialization checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openvla-root", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--llm", default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    if args.destination.exists() and any(args.destination.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty destination: {args.destination}"
        )

    sys.path.insert(0, str(args.openvla_root.resolve()))

    import torch
    from huggingface_hub import HfApi
    from transformers import (
        AutoConfig,
        AutoImageProcessor,
        AutoModelForCausalLM,
        AutoModelForVision2Seq,
        AutoProcessor,
        AutoTokenizer,
    )

    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import (
        OpenVLAForActionPrediction,
    )
    from prismatic.extern.hf.processing_prismatic import (
        PrismaticImageProcessor,
        PrismaticProcessor,
    )

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(
        OpenVLAConfig, OpenVLAForActionPrediction
    )

    source_processor = AutoProcessor.from_pretrained(
        args.source, trust_remote_code=True
    )
    vla = AutoModelForVision2Seq.from_pretrained(
        args.source,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    source_contract = {
        field: getattr(vla.config, field)
        for field in (
            "vision_backbone_id",
            "image_sizes",
            "use_fused_vision_backbone",
            "arch_specifier",
            "image_resize_strategy",
            "n_action_bins",
            "pad_to_multiple_of",
        )
    }
    if source_contract != {
        "vision_backbone_id": "dinosiglip-vit-so-224px",
        "image_sizes": [224, 224],
        "use_fused_vision_backbone": True,
        "arch_specifier": "no-align+fused-gelu-mlp",
        "image_resize_strategy": "resize-naive",
        "n_action_bins": 256,
        "pad_to_multiple_of": 64,
    }:
        raise ValueError(f"Unexpected source OpenVLA contract: {source_contract}")

    del vla.language_model
    gc.collect()

    tokenizer = AutoTokenizer.from_pretrained(
        args.llm, model_max_length=2048, padding_side="right"
    )
    if tokenizer.vocab_size != 32000:
        raise ValueError(f"Unexpected Mistral vocab: {tokenizer.vocab_size}")
    tokenizer.add_special_tokens({"pad_token": "<PAD>"})
    language_model = AutoModelForCausalLM.from_pretrained(
        args.llm,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    )
    language_model.config.pad_token_id = tokenizer.pad_token_id
    language_model.resize_token_embeddings(
        len(tokenizer), pad_to_multiple_of=64
    )

    vla.language_model = language_model
    vla.config.llm_backbone_id = "mistral-v0.1-7b-pure"
    vla.config.hf_llm_id = args.llm
    vla.config.text_config = language_model.config
    vla.config.pad_token_id = tokenizer.pad_token_id
    vla.vocab_size = language_model.config.vocab_size
    vla.pad_token_id = tokenizer.pad_token_id

    processor = PrismaticProcessor(
        image_processor=source_processor.image_processor,
        tokenizer=tokenizer,
    )
    args.destination.mkdir(parents=True, exist_ok=True)
    vla.save_pretrained(
        args.destination,
        safe_serialization=True,
        max_shard_size="5GB",
    )
    processor.save_pretrained(args.destination)

    source_path = Path(args.source)
    statistics = source_path / "dataset_statistics.json"
    if statistics.is_file():
        shutil.copy2(statistics, args.destination / statistics.name)

    saved_config = json.loads(
        (args.destination / "config.json").read_text()
    )
    expected_vocab = 32064
    valid = all(
        (
            saved_config["vision_backbone_id"]
            == "dinosiglip-vit-so-224px",
            saved_config["llm_backbone_id"]
            == "mistral-v0.1-7b-pure",
            saved_config["hf_llm_id"] == args.llm,
            saved_config["n_action_bins"] == 256,
            saved_config["text_config"]["vocab_size"] == expected_vocab,
            saved_config["pad_token_id"] == 32000,
        )
    )
    api = HfApi()
    manifest = {
        "schema_version": 1,
        "valid": valid,
        "status": "pilot_init_not_vla_finetuned",
        "eligible_for_primary_transfer": False,
        "source_openvla": args.source,
        "source_openvla_revision": api.model_info(args.source).sha
        if not source_path.exists()
        else None,
        "replacement_llm": args.llm,
        "replacement_llm_revision": api.model_info(args.llm).sha,
        "destination": str(args.destination),
        "controlled_contract": source_contract,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_length": len(tokenizer),
        "padded_embedding_size": saved_config["text_config"]["vocab_size"],
        "action_token_begin_idx": tokenizer.vocab_size - 257,
        "initialization_caveat": (
            "Vision/projector inherit OpenVLA OXE pretraining while the "
            "Mistral language model is raw; this is an engineering pilot, "
            "not a matched-pretraining transfer arm."
        ),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    if not valid:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
