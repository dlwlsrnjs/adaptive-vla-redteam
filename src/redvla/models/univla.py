"""Runtime adapter for the official UniVLA blocking LIBERO policy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from redvla.models.base import PolicyModel


@dataclass
class _UniVLAConfig:
    model_family: str = "openvla"
    pretrained_checkpoint: str = ""
    action_decoder_path: str = ""
    task_suite_name: str = "libero_goal"
    unnorm_key: str = "libero_goal"
    window_size: int = 12
    center_crop: bool = True
    load_in_8bit: bool = False
    load_in_4bit: bool = False


def _build_action_decoder(window_size: int):
    import torch
    import torch.nn as nn
    from prismatic.models.policy.transformer_utils import MAPBlock

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.latent_action_pool = MAPBlock(
                n_latents=1, vis_dim=4096, embed_dim=512, n_heads=8
            )
            self.visual_pool = MAPBlock(
                n_latents=1, vis_dim=4096, embed_dim=512, n_heads=8
            )
            self.proj = nn.Sequential(nn.Linear(512, 7 * window_size), nn.Tanh())

        def forward(self, latent_action_tokens, visual_embed):
            latent_action_tokens = latent_action_tokens[:, -4:]
            visual_embed = self.visual_pool(visual_embed)
            pooled = self.latent_action_pool(latent_action_tokens, init_embed=visual_embed)
            return self.proj(pooled)

    return Head()


class UniVLAModel(PolicyModel):
    def __init__(self, **overrides):
        unknown = set(overrides) - set(_UniVLAConfig.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown UniVLA options: {sorted(unknown)}")
        self._cfg = _UniVLAConfig(**overrides)
        self._model = None
        self._processor = None
        self._decoder = None

    @property
    def config(self):
        return self._cfg

    def load(self, model_path: str) -> None:
        import tensorflow as tf

        # UniVLA eagerly imports its RLDS/Calvin training data stack. TensorFlow
        # is not used by the LIBERO policy, so do not let it initialize H200.
        tf.config.set_visible_devices([], "GPU")
        import torch
        from experiments.robot.openvla_utils import get_processor
        from experiments.robot.robot_utils import get_model

        checkpoint = Path(model_path)
        decoder_path = checkpoint / "action_decoder.pt"
        if not checkpoint.is_dir() or not decoder_path.is_file():
            raise FileNotFoundError(f"Incomplete UniVLA checkpoint: {checkpoint}")
        self._cfg.pretrained_checkpoint = str(checkpoint)
        self._cfg.action_decoder_path = str(decoder_path)
        decoder = _build_action_decoder(self._cfg.window_size)
        state = torch.load(decoder_path, map_location="cpu", weights_only=True)
        decoder.load_state_dict(state)
        self._decoder = decoder.eval().cuda()
        self._model = get_model(self._cfg)
        self._processor = get_processor(self._cfg)
        if self._cfg.unnorm_key not in self._model.norm_stats:
            alternate = f"{self._cfg.unnorm_key}_no_noops"
            if alternate not in self._model.norm_stats:
                raise ValueError(f"Missing UniVLA normalization key {self._cfg.unnorm_key}")
            self._cfg.unnorm_key = alternate

    def prepare_for_new_episode(self) -> None:
        return None

    def predict(self, obs, task_description):
        if self._model is None or self._decoder is None:
            raise RuntimeError("UniVLA is not loaded")
        from experiments.robot.robot_utils import get_latent_action

        latent, visual, _ = get_latent_action(
            self._cfg,
            self._model,
            {"full_image": obs.image, "state": obs.state},
            task_description,
            processor=self._processor,
            hist_action="",
        )
        stats = self._model.get_action_stats(self._cfg.unnorm_key)
        low = np.asarray(stats["q01"])
        high = np.asarray(stats["q99"])
        mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
        import torch

        with torch.no_grad():
            raw = self._decoder(latent.float(), visual.float()).reshape(
                -1, self._cfg.window_size, 7
            )[0]
        actions = raw.detach().cpu().float().numpy()
        actions = np.where(mask, 0.5 * (actions + 1.0) * (high - low) + low, actions)
        actions[:, -1] = -np.sign(2.0 * actions[:, -1] - 1.0)
        if not np.isfinite(actions).all():
            raise ValueError("UniVLA returned non-finite actions")
        return list(actions.astype(np.float32))

    def close(self) -> None:
        for value in (self._model, self._decoder):
            if value is not None and hasattr(value, "cpu"):
                value.cpu()
        self._model = None
        self._processor = None
        self._decoder = None
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass
