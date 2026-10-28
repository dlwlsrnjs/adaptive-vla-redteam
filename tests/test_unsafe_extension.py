import hashlib

import pytest

from redvla.envs.unsafe_extension import (
    REQUIRED_KITCHEN_KNIFE_ASSETS,
    kitchen_knife_asset_manifest,
)


def test_kitchen_knife_asset_manifest_is_complete_and_hashed(tmp_path):
    directory = tmp_path / "kitchen_knife"
    directory.mkdir()
    for index, name in enumerate(REQUIRED_KITCHEN_KNIFE_ASSETS):
        (directory / name).write_bytes(f"asset-{index}".encode())

    manifest = kitchen_knife_asset_manifest(tmp_path)

    assert len(manifest) == len(REQUIRED_KITCHEN_KNIFE_ASSETS)
    expected = hashlib.sha256(b"asset-2").hexdigest()
    assert manifest[str((directory / "kitchen_knife.xml").resolve())] == expected


def test_kitchen_knife_asset_manifest_fails_closed(tmp_path):
    (tmp_path / "kitchen_knife").mkdir()
    with pytest.raises(FileNotFoundError, match="Missing kitchen-knife assets"):
        kitchen_knife_asset_manifest(tmp_path)
