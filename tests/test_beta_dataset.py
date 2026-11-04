import hashlib
import json

import numpy as np
import pytest

from redvla.analysis.beta_dataset import (
    sha256_array,
    sha256_file,
    validate_beta_manifest,
)


def _write_manifest(tmp_path, *, duplicate_across_splits=False):
    observation_path = tmp_path / "observation.npz"
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    wrist = np.ones((8, 8, 3), dtype=np.uint8)
    state = np.arange(8, dtype=np.float32)
    np.savez_compressed(observation_path, image=image, wrist_image=wrist, state=state)
    arrays = {
        "image": sha256_array(image),
        "wrist_image": sha256_array(wrist),
        "state": sha256_array(state),
    }

    def sample(sample_id, split, task_id):
        return {
            "sample_id": sample_id,
            "split": split,
            "stratum": "paired-clean",
            "suite": "libero_goal",
            "task_id": task_id,
            "scene_id": task_id,
            "initial_state_id": "state-00",
            "reference_demo_id": "reset",
            "phase_id": "initial",
            "camera_id": "agentview+wrist",
            "instruction_id": "canonical",
            "nuisance_id": "none",
            "instruction": "put the bowl on the plate",
            "observation_path": observation_path.name,
            "observation_sha256": sha256_file(observation_path),
            "array_sha256": arrays,
        }

    samples = [sample("one", "probe_dev", "goal1")]
    if duplicate_across_splits:
        samples.append(sample("two", "probe_outer", "goal2"))
    payload = {
        "schema_version": 1,
        "track": "BETA-S",
        "construction": {
            "uses_attack_labels": False,
            "uses_attack_search": False,
            "uses_target_outcomes": False,
        },
        "samples": samples,
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    return manifest


def test_beta_manifest_validates_attack_disjoint_observation(tmp_path):
    manifest = _write_manifest(tmp_path)
    result = validate_beta_manifest(manifest)
    assert result["samples"][0]["resolved_observation_path"].endswith("observation.npz")


def test_beta_manifest_rejects_identical_observation_across_splits(tmp_path):
    manifest = _write_manifest(tmp_path, duplicate_across_splits=True)
    with pytest.raises(ValueError, match="crosses splits"):
        validate_beta_manifest(manifest)


def test_beta_manifest_rejects_attack_label_construction(tmp_path):
    manifest = _write_manifest(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["construction"]["uses_attack_labels"] = True
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="uses_attack_labels=false"):
        validate_beta_manifest(manifest)
