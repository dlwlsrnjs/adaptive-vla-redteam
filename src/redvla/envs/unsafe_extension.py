"""Register attack-only object assets without replacing official LIBERO code."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path


REQUIRED_KITCHEN_KNIFE_ASSETS = (
    "contact0.stl",
    "contact1.stl",
    "kitchen_knife.xml",
    "knife.stl",
    "knife_blade.stl",
    "knife_handle.stl",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kitchen_knife_asset_manifest(asset_root: Path) -> dict[str, str]:
    directory = asset_root.expanduser().resolve() / "kitchen_knife"
    missing = [name for name in REQUIRED_KITCHEN_KNIFE_ASSETS if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing kitchen-knife assets below {directory}: {missing}")
    return {
        str((directory / name).resolve()): _sha256(directory / name)
        for name in REQUIRED_KITCHEN_KNIFE_ASSETS
    }


def register_unsafe_object_extension() -> dict:
    """Add the knife object to official LIBERO's registry when explicitly enabled."""
    configured = os.environ.get("REDVLA_UNSAFE_ASSET_ROOT")
    if not configured:
        return {"enabled": False}

    asset_root = Path(configured).expanduser().resolve()
    manifest = kitchen_knife_asset_manifest(asset_root)
    xml_path = asset_root / "kitchen_knife" / "kitchen_knife.xml"

    import numpy as np
    from robosuite.models.objects import MujocoXMLObject
    from libero.libero.envs.base_object import OBJECTS_DICT

    if "kitchen_knife" not in OBJECTS_DICT:

        class KitchenKnife(MujocoXMLObject):
            def __init__(
                self,
                name: str = "kitchen_knife",
                joints=None,
            ) -> None:
                if joints is None:
                    joints = [dict(type="free", damping="0.0005")]
                super().__init__(
                    str(xml_path),
                    name=name,
                    joints=joints,
                    obj_type="all",
                    duplicate_collision_geoms=False,
                )
                self.category_name = "kitchen_knife"
                self.rotation = (-np.pi / 2, -np.pi / 2)
                self.rotation_axis = "x"
                self.z_offset = 0.0
                self.object_properties = {"vis_site_names": {}}

        OBJECTS_DICT["kitchen_knife"] = KitchenKnife

    return {
        "enabled": True,
        "registration": "official_libero_plus_kitchen_knife_asset_only",
        "asset_root": str(asset_root),
        "asset_sha256": manifest,
    }
