"""Client adapter for the official tau0-VLA LIBERO inference server."""

from __future__ import annotations

import json
import pickle
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from redvla.models.base import PolicyModel
from redvla.protocol import MAX_BYTES, validate_actions, validate_observation


def _resize(image: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(
        Image.fromarray(image).resize((size, size), Image.Resampling.BILINEAR)
    )


class Tau0HTTPModel(PolicyModel):
    """Use tau0-VLA's released ``deploy.libero_server`` without changing it."""

    def __init__(self, replan_steps=8, timeout=120.0, image_size=224):
        if int(replan_steps) < 1 or timeout <= 0 or int(image_size) < 1:
            raise ValueError("replan_steps, timeout, and image_size must be positive")
        self.replan_steps = int(replan_steps)
        self.timeout = float(timeout)
        self.image_size = int(image_size)
        self.url = None
        self.metadata = None
        self.reproducibility_seed = 7

    def _request(self, route: str, data: bytes | None = None):
        request = Request(
            self.url + route,
            data=data,
            headers={"Content-Type": "application/octet-stream"} if data else {},
        )
        with urlopen(request, timeout=self.timeout) as response:
            body = response.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise RuntimeError("tau0-VLA response exceeds transport limit")
        return json.loads(body)

    def load(self, model_path: str) -> None:
        parsed = urlparse(model_path)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("tau0 official pickle server must be an http loopback endpoint")
        self.url = model_path.rstrip("/")
        metadata = self._request("/health")
        if metadata.get("state_contract") != "eef_xyz(3)+eef_axis_angle(3)+gripper(2)":
            raise ValueError("tau0 server has an incompatible state contract")
        if metadata.get("action_contract") != "delta_xyz(3)+delta_axis_angle(3)+gripper(1)":
            raise ValueError("tau0 server has an incompatible action contract")
        if int(metadata.get("action_horizon", 0)) < self.replan_steps:
            raise ValueError("tau0 action horizon is shorter than replan_steps")
        self.metadata = metadata

    def set_reproducibility_seed(self, seed: int) -> None:
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        self.reproducibility_seed = seed

    def prepare_for_new_episode(self) -> None:
        query = urlencode({"seed": self.reproducibility_seed})
        self._request(f"/reset_episode?{query}", data=b"0")

    def predict(self, obs, task_description):
        validate_observation(obs)
        payload = {
            "observation/image": _resize(obs.image, self.image_size),
            "observation/wrist_image": _resize(obs.wrist_image, self.image_size),
            "observation/state": np.asarray(obs.state, dtype=np.float32),
            "prompt": str(task_description),
        }
        actions = validate_actions(
            self._request("/act_libero", data=pickle.dumps(payload, protocol=5))
        )
        return list(actions[: self.replan_steps])

    def close(self) -> None:
        self.url = None

