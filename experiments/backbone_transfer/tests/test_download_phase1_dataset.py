from experiments.backbone_transfer.analysis.download_phase1_dataset import (
    EXPECTED_DATASETS,
    inventory_dataset,
)


def test_inventory_dataset_requires_all_suites_and_records(tmp_path):
    for name in EXPECTED_DATASETS:
        dataset = tmp_path / name / "1.0.0"
        dataset.mkdir(parents=True)
        (dataset / "example.tfrecord-00000-of-00001").write_bytes(b"data")

    result = inventory_dataset(tmp_path, "abc123")

    assert result["valid"] is True
    assert result["tfrecord_file_count"] == 4
    assert result["total_bytes"] == 16


def test_inventory_dataset_rejects_missing_suite(tmp_path):
    result = inventory_dataset(tmp_path, "abc123")

    assert result["valid"] is False
