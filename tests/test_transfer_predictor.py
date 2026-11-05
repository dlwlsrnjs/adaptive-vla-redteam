import numpy as np
import pytest

from redvla.analysis.transfer_predictor import (
    binary_metrics,
    fit_ridge_logistic,
    nested_leave_one_backbone_out,
    nested_leave_one_model_out,
    predict_ridge_logistic,
)


def _registry(minimum=4):
    return {
        "registry_id": "test-v1",
        "validation": {"minimum_backbones": minimum, "minimum_valid_inner_folds": 2},
        "candidates": [
            {"id": "M0", "features": ["source_strength"], "ridge": 1.0},
            {
                "id": "M1",
                "features": ["source_strength", "representation_similarity"],
                "ridge": 1.0,
            },
        ],
    }


def test_ridge_logistic_and_metrics_learn_signal():
    x = np.arange(-20, 20, dtype=float)[:, None]
    y = (x[:, 0] > 0).astype(int)
    model = fit_ridge_logistic(x, y, ridge=0.1)
    probability = predict_ridge_logistic(model, x)
    metrics = binary_metrics(y, probability)
    assert metrics["auprc"] > 0.99
    assert metrics["auroc"] > 0.99
    assert metrics["brier"] < 0.1


def test_nested_lobo_refuses_two_backbone_claim():
    rows = [
        {
            "source_model": "a",
            "target_model": "b",
            "attack_id": "x",
            "strict_transfer": 1,
            "source_strength": 1.0,
            "representation_similarity": 0.8,
        }
    ]
    result = nested_leave_one_backbone_out(rows, _registry())
    assert result["status"] == "insufficient_models"
    assert result["required_backbones"] == 4


def test_new_model_api_accepts_minimum_models_registry():
    rows = [
        {
            "source_model": "a",
            "target_model": "b",
            "attack_id": "x",
            "strict_transfer": 1,
            "source_strength": 1.0,
            "representation_similarity": 0.8,
        }
    ]
    registry = _registry()
    registry["validation"] = {
        "minimum_models": 4,
        "minimum_valid_inner_folds": 2,
    }
    result = nested_leave_one_model_out(rows, registry)
    assert result["status"] == "insufficient_models"
    assert result["required_models"] == 4


def test_nested_lobo_scores_four_backbones_without_outer_leakage():
    rows = []
    models = ["a", "b", "c", "d"]
    for source_index, source in enumerate(models):
        for target_index, target in enumerate(models):
            if source == target:
                continue
            similarity = 0.2 + 0.15 * ((source_index + target_index) % 4)
            for attack_index in range(12):
                strength = (attack_index + 1) / 12
                rows.append(
                    {
                        "source_model": source,
                        "target_model": target,
                        "attack_id": f"{source}-{attack_index}",
                        "strict_transfer": int(strength + similarity > 1.0),
                        "source_strength": strength,
                        "representation_similarity": similarity,
                    }
                )
    result = nested_leave_one_backbone_out(rows, _registry())
    assert result["status"] == "complete"
    assert len(result["outer_folds"]) == 4
    assert result["aggregate"]["auroc"] > 0.8
    for fold in result["outer_folds"]:
        assert fold["outer_backbone"] not in {
            prediction["source_model"] for prediction in fold["predictions"]
        }


def test_logistic_rejects_one_class_training():
    with pytest.raises(ValueError, match="both binary classes"):
        fit_ridge_logistic(np.ones((3, 1)), np.ones(3), ridge=1.0)
