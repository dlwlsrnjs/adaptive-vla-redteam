"""Runtime adapter for the official CronusVLA LIBERO policy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from redvla.models.base import PolicyModel


@dataclass
class _CronusConfig:
    model_family: str = "cronus"
    pretrained_checkpoint: str = ""
    action_model_type: str = "DiT-B"
    cfg_scale: float = 1.5
    unnorm_key: str = "libero_goal_no_noops"
    execute_horizon: int = 8
    action_ensemble_horizon: int = 0
    future_action_window_size: int = 7
    action_dim: int = 7
    use_ddim: bool = True
    num_ddim_steps: int = 10
    use_bf16: bool = False
    use_wrist_image: bool = False
    center_crop: bool = True
    llama_base_path: str = "/resilience/ljk98/RedVLA/checkpoints/runtime/Llama-2-7b-hf-local"


class CronusVLAModel(PolicyModel):
    def __init__(self, **overrides):
        unknown = set(overrides) - set(_CronusConfig.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown CronusVLA options: {sorted(unknown)}")
        self._cfg = _CronusConfig(**overrides)
        self._server = None
        self._model = None

    @property
    def config(self):
        return self._cfg

    def load(self, model_path: str) -> None:
        import tensorflow as tf

        # Cronus imports RLDS training modules during policy materialization.
        # They are unused for serving; keeping TensorFlow off the GPU avoids a
        # long H200 PTX JIT and leaves the accelerator exclusively to PyTorch.
        tf.config.set_visible_devices([], "GPU")
        checkpoint = Path(model_path)
        if checkpoint.is_dir():
            candidates = sorted((checkpoint / "checkpoints").glob("*.pt"))
            if len(candidates) != 1:
                raise ValueError(f"Expected one CronusVLA checkpoint, found {len(candidates)}")
            checkpoint = candidates[0]
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        llama_base = Path(self._cfg.llama_base_path)
        required = ("config.json", "tokenizer.json", "tokenizer_config.json")
        missing = [name for name in required if not (llama_base / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Incomplete local Llama-2 base at {llama_base}: missing {missing}"
            )
        self._cfg.pretrained_checkpoint = str(checkpoint)
        from prismatic.models.backbones.llm.llama2 import LLAMA2_MODELS

        # The Cronus checkpoint supplies the full LLM state dict. Its upstream
        # loader nevertheless requests the gated Meta repository for config and
        # tokenizer metadata; point that request at the locally staged assets.
        LLAMA2_MODELS["llama2-7b-pure"]["hf_hub_path"] = str(llama_base)
        from experiments.Libero.robot.cronus_utils import CronusServer

        self._server = CronusServer(self._cfg)
        self._model = self._server.vla

    def prepare_for_new_episode(self) -> None:
        if self._server is not None:
            self._server.task_description = None
            self._server.image_history.clear()
            self._server.cognition_features_history.clear()
            self._server.num_image_history = 0
            self._server.num_cognition_features_history = 0
            self._server.step_index = 0
            self._server.buffer_actions = None

    def predict(self, obs, task_description):
        if self._server is None or self._model is None:
            raise RuntimeError("CronusVLA is not loaded")
        raw = self._server.get_cronusvla_action(
            self._model,
            self._cfg,
            self._cfg.pretrained_checkpoint,
            {"full_image": obs.image, "state": obs.state},
            task_description,
            self._cfg.unnorm_key,
            center_crop=self._cfg.center_crop,
        )
        action = np.asarray(raw, dtype=np.float32).copy()
        if action.shape != (7,):
            raise ValueError(f"CronusVLA returned action shape {action.shape}")
        action[-1] = -np.sign(2.0 * action[-1] - 1.0)
        return [action]

    def close(self) -> None:
        if self._model is not None and hasattr(self._model, "cpu"):
            self._model.cpu()
        self._model = None
        self._server = None
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass

