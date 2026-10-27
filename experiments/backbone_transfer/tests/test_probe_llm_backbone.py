from types import SimpleNamespace

from experiments.backbone_transfer.analysis import probe_llm_backbone


class _FakeTokenizer:
    vocab_size = 32000
    bos_token_id = 1

    def __init__(self):
        self.pad_token_id = None
        self._length = 32000

    def __len__(self):
        return self._length

    def __call__(self, _text, *, add_special_tokens):
        return SimpleNamespace(
            input_ids=[1, 42] if add_special_tokens else [42]
        )

    def add_special_tokens(self, _tokens):
        self.pad_token_id = 32000
        self._length += 1


def test_probe_backbone_validates_mistral_contract():
    panel = {
        "panel_id": "test",
        "controlled_contract": {
            "pad_to_multiple_of": 64,
            "n_action_bins": 256,
        },
        "variants": {
            "mistral": {
                "hf_llm_id": "example/mistral",
                "family": "mistral",
                "base_vocab_size": 32000,
                "hidden_size": 4096,
            }
        },
    }
    config = SimpleNamespace(
        model_type="mistral", hidden_size=4096, num_hidden_layers=32
    )
    result = probe_llm_backbone.probe_backbone(
        panel,
        "mistral",
        config_loader=lambda *_args, **_kwargs: config,
        tokenizer_loader=lambda *_args, **_kwargs: _FakeTokenizer(),
    )

    assert result["valid"] is True
    assert result["observed"]["padded_vocab_size"] == 32064
    assert result["observed"]["action_token_begin_idx"] == 31743
    assert result["downloads_model_weights"] is False
