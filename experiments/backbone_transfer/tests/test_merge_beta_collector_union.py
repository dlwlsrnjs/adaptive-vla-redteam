import json

import numpy as np

from experiments.backbone_transfer.analysis.merge_beta_collector_union import (
    _canonical_sha256,
    merge,
)
from redvla.analysis.beta_dataset import sha256_array, sha256_file


def _collector_manifest(root, model_id, image_value):
    root.mkdir()
    observation = root / "observation.npz"
    image = np.full((8, 8, 3), image_value, dtype=np.uint8)
    wrist = np.ones((8, 8, 3), dtype=np.uint8)
    state = np.arange(8, dtype=np.float32)
    np.savez_compressed(observation, image=image, wrist_image=wrist, state=state)
    sample = {
        "sample_id": f"{model_id}-sample",
        "split": "probe_dev",
        "stratum": "paired-clean",
        "suite": "libero_goal",
        "task_id": "put_the_bowl_on_the_plate",
        "scene_id": "put_the_bowl_on_the_plate",
        "initial_state_id": "state-00",
        "reference_demo_id": f"collector-{model_id}",
        "phase_id": "path_q000",
        "camera_id": "agentview+wrist",
        "instruction_id": "canonical",
        "nuisance_id": "none",
        "instruction": "put the bowl on the plate",
        "observation_path": observation.name,
        "observation_sha256": sha256_file(observation),
        "array_sha256": {
            "image": sha256_array(image),
            "wrist_image": sha256_array(wrist),
            "state": sha256_array(state),
        },
        "collector": {"model_id": model_id, "success": True},
    }
    payload = {
        "schema_version": 1,
        "dataset_id": f"collector-{model_id}",
        "track": "BETA-S",
        "construction": {
            "uses_attack_labels": False,
            "uses_attack_search": False,
            "uses_target_outcomes": False,
        },
        "collector": {"model_id": model_id},
        "episodes": [{"success": True}],
        "samples": [sample],
    }
    payload["payload_sha256"] = _canonical_sha256(payload)
    path = root / "beta-s-manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_merge_beta_collector_union_deduplicates_exact_inputs(tmp_path):
    first = _collector_manifest(tmp_path / "first", "model-a", 0)
    second = _collector_manifest(tmp_path / "second", "model-b", 0)
    result = merge([first, second], tmp_path / "union")
    assert result["source_samples"] == 2
    assert result["unique_samples"] == 1
    assert result["exact_duplicates_removed"] == 1
    union = json.loads(
        (tmp_path / "union" / "beta-s-union-manifest.json").read_text()
    )
    assert len(union["samples"][0]["collector_sources"]) == 2
