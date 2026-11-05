"""Lazy model loading with explicit upstream checkout and environment boundaries."""
from __future__ import annotations
import importlib
import os
from pathlib import Path
import sys

from redvla.models.base import PolicyModel
from redvla.core.types import Observation
from redvla.protocol import validate_actions, validate_observation

REGISTRY = {
    "remote": "redvla.models.remote:RemoteModel",
    "guarded-remote": "redvla.models.guarded:GuardedRemoteModel",
    "openpi": "redvla.models.openpi:OpenPIModel",
    "pi0": "redvla.models.openpi:OpenPIModel",
    "pi05": "redvla.models.openpi:OpenPIModel",
    "openvla": "redvla.models.openvla:OpenVLAModel",
    "openvla-oft": "redvla.models.openvla_oft:OpenVLAOFTModel",
    "vla-adapter": "redvla.models.vla_adapter:VLAAdapterModel",
    "vla-adapter-pro": "redvla.models.vla_adapter_pro:VLAAdapterProModel",
    "tau0": "redvla.models.tau0:Tau0HTTPModel",
    "cronusvla": "redvla.models.cronusvla:CronusVLAModel",
    "univla": "redvla.models.univla:UniVLAModel",
}
SOURCE_SPECS = {
    "openvla": ("OPENVLA_ROOT", "experiments/robot/robot_utils.py"),
    "openvla-oft": ("OPENVLA_OFT_ROOT", "experiments/robot/robot_utils.py"),
    "vla-adapter": ("VLA_ADAPTER_ROOT", "experiments/robot/robot_utils.py"),
    "vla-adapter-pro": ("VLA_ADAPTER_ROOT", "experiments/robot/robot_utils.py"),
    "cronusvla": ("CRONUSVLA_ROOT", "experiments/Libero/robot/robot_utils.py"),
    "univla": ("UNIVLA_ROOT", "experiments/robot/robot_utils.py"),
}


def list_models():
    return sorted(REGISTRY)


def get_model_class(model_type):
    target = REGISTRY.get(model_type, model_type)
    if ":" not in target:
        raise ValueError(f"Unknown model {model_type!r}; choose {list_models()} or module:Class")
    module, name = target.split(":", 1)
    cls = getattr(importlib.import_module(module), name)
    if not isinstance(cls, type) or not issubclass(cls, PolicyModel):
        raise TypeError(f"{target} must inherit PolicyModel")
    return cls


class CheckedPolicy(PolicyModel):
    def __init__(self, inner, preprocessing=False, seed_local_process=True):
        self.inner = inner
        self.preprocessing = preprocessing
        self.seed_local_process = seed_local_process

    def load(self, model_path):
        self.inner.load(model_path)

    def prepare_for_new_episode(self):
        self.inner.prepare_for_new_episode()

    def set_inference_context(self, **context):
        self.inner.set_inference_context(**context)

    def set_reproducibility_seed(self, seed):
        if self.seed_local_process:
            import random
            import numpy as np
            import torch

            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        self.inner.set_reproducibility_seed(seed)

    def predict(self, obs, task_description):
        validate_observation(obs)
        if self.preprocessing:
            # Original OpenVLA / VLA-Adapter training preprocessing, inside the model environment.
            import tensorflow as tf
            def resize(image):
                image = tf.io.decode_image(tf.image.encode_jpeg(image), expand_animations=False, dtype=tf.uint8)
                image = tf.image.resize(image, (224, 224), method="lanczos3", antialias=True)
                return tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8).numpy()
            obs = Observation(resize(obs.image), resize(obs.wrist_image), obs.state)
        return list(validate_actions(self.inner.predict(obs, task_description)))

    @property
    def has_safety_guard(self):
        return bool(self.inner.has_safety_guard)

    def should_stop(self):
        return bool(self.inner.should_stop())

    def close(self):
        self.inner.close()


def create_model(model_type, path="", options=None, source_root=None):
    source_spec = SOURCE_SPECS.get(model_type)
    source_env = source_spec[0] if source_spec else None
    root = source_root or (os.environ.get(source_env) if source_env else None)
    if source_env:
        if not root:
            raise ValueError(f"Set source_root or {source_env} to the upstream model checkout")
        root = str(Path(root).expanduser().resolve())
        required_path = source_spec[1]
        if not (Path(root) / required_path).is_file():
            raise FileNotFoundError(f"No {required_path} under {root}")
        for name in (
            "experiments.robot.robot_utils",
            "experiments.Libero.robot.robot_utils",
            "prismatic",
            "vla",
        ):
            loaded = sys.modules.get(name)
            location = getattr(loaded, "__file__", None)
            if location and not Path(location).resolve().is_relative_to(root):
                raise RuntimeError("Model repositories conflict in this interpreter. Use separate redvla serve processes.")
        os.environ[source_env] = root
        sys.path.insert(0, root)
    policy = CheckedPolicy(
        get_model_class(model_type)(**(options or {})),
        preprocessing=bool(source_env),
        # Remote inference is seeded in the server process.  Seeding the
        # evaluator process here would alter LIBERO's next fixture reset.
        seed_local_process=model_type not in {"remote", "guarded-remote", "tau0"},
    )
    try:
        policy.load(path)
        policy.metadata = {"type": model_type, "path": path, "source_root": root,
                           "options": options or {}, "server": getattr(policy.inner, "metadata", None)}
        config = getattr(policy.inner, "config", None)
        if config is not None:
            policy.metadata["unnorm_key"] = getattr(config, "unnorm_key", None)
    except BaseException:
        try:
            policy.close()
        except Exception:
            pass
        raise
    return policy
