import json
from pathlib import Path

import pytest

from redvla.analysis.pretrained_panel import audit_panel, validate_panel


def _model(model_id: str, checkout: str, revision: str) -> dict:
    return {
        "id": model_id,
        "paper_name": model_id,
        "family": "test",
        "redvla_adapter": "openvla",
        "transport": "http",
        "source": {
            "repo": "https://example.test/repo.git",
            "checkout": checkout,
            "revision": revision,
            "required_paths": ["required.py"],
        },
        "checkpoint": {
            "uri": f"hf://example/{model_id}",
            "runtime_path": "/definitely/not/visible",
            "required_files": ["config.json"],
        },
        "upstream_checkpoint_public": True,
        "redvla_release_validation": "test",
        "stage": 1,
    }


def test_panel_rejects_duplicate_model_ids():
    revision = "a" * 40
    panel = {
        "schema_version": 1,
        "panel_id": "test",
        "models": [_model("same", "a", revision), _model("same", "b", revision)],
    }
    with pytest.raises(ValueError, match="duplicate"):
        validate_panel(panel)


def test_repository_panel_schema_is_valid():
    panel_path = (
        Path(__file__).parents[1]
        / "experiments/backbone_transfer/configs/pretrained_vla_panel_v1.json"
    )
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    validate_panel(panel)
    assert len(panel["models"]) == 6
    assert {model["paper_name"] for model in panel["models"]} == {
        "OpenVLA",
        "OpenVLA-OFT",
        "VLA-Adapter",
        "VLA-Adapter-Pro",
        "pi0",
        "pi0.5",
    }


def test_audit_does_not_treat_public_uri_as_runtime_ready(tmp_path):
    revision = "b" * 40
    panel = {
        "schema_version": 1,
        "panel_id": "test",
        "models": [_model("one", "missing", revision), _model("two", "missing2", revision)],
    }
    report = audit_panel(panel, repository_root=tmp_path)
    assert report["runtime_ready_count"] == 0
    assert all(not model["runtime_ready"] for model in report["models"])
