import importlib.util
import json
from pathlib import Path


MODULE_PATH = (
    Path(__file__).parents[1] / "analysis" / "validate_backbone_contract.py"
)
SPEC = importlib.util.spec_from_file_location("validate_backbone_contract", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

PANEL_PATH = Path(__file__).parents[1] / "configs" / "phase1_backbone_panel.json"


def _config(llm_backbone_id, hf_llm_id):
    return {
        "vision_backbone_id": "dinosiglip-vit-so-224px",
        "image_sizes": [224, 224],
        "use_fused_vision_backbone": True,
        "arch_specifier": "no-align+fused-gelu-mlp",
        "image_resize_strategy": "resize-naive",
        "n_action_bins": 256,
        "pad_to_multiple_of": 64,
        "llm_backbone_id": llm_backbone_id,
        "hf_llm_id": hf_llm_id,
        "pad_token_id": 32000,
        "text_config": {"vocab_size": 32064},
    }


def test_official_llama_checkpoint_contract_is_valid():
    panel = json.loads(PANEL_PATH.read_text())
    result = MODULE.validate_checkpoint_config(
        _config("llama2-7b-pure", "meta-llama/Llama-2-7b-hf"),
        panel,
        "llama2_7b",
    )
    assert result["valid"] is True
    assert result["derived_action_token_contract"] == {
        "base_vocab_size": 32000,
        "padded_vocab_size": 32064,
        "action_token_begin_idx": 31743,
        "action_token_id_min_exclusive": 31743,
        "action_token_id_max_inclusive": 31999,
        "n_action_bins": 256,
    }


def test_wrong_vision_or_llm_is_rejected():
    panel = json.loads(PANEL_PATH.read_text())
    config = _config("llama2-7b-pure", "meta-llama/Llama-2-7b-hf")
    config["vision_backbone_id"] = "clip-vit-l-336px"
    result = MODULE.validate_checkpoint_config(config, panel, "mistral_v01_7b")
    assert result["valid"] is False
    assert "vision_backbone_id" in result["mismatches"]
    assert "llm_backbone_id" in result["mismatches"]


def test_untrained_mistral_is_not_primary_eligible_even_if_shape_matches():
    panel = json.loads(PANEL_PATH.read_text())
    result = MODULE.validate_checkpoint_config(
        _config("mistral-v0.1-7b-pure", "mistralai/Mistral-7B-v0.1"),
        panel,
        "mistral_v01_7b",
    )
    assert result["valid"] is True
    assert result["checkpoint_status"] == "not_trained"
    assert result["eligible_for_primary_transfer"] is False
