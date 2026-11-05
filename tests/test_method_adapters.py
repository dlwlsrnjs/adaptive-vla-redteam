import io
import json
import pickle
from unittest.mock import patch

import numpy as np
import pytest

from redvla.core.types import Observation
from redvla.models.cronusvla import CronusVLAModel
from redvla.models.factory import get_model_class, list_models
from redvla.models.tau0 import Tau0HTTPModel
from redvla.models.univla import UniVLAModel


class _Response:
    def __init__(self, value):
        self._body = json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self, _limit):
        return self._body


def _observation():
    return Observation(
        image=np.zeros((256, 256, 3), dtype=np.uint8),
        wrist_image=np.zeros((256, 256, 3), dtype=np.uint8),
        state=np.arange(8, dtype=np.float32),
    )


def test_method_adapters_are_lazily_registered():
    assert {"tau0", "cronusvla", "univla"} <= set(list_models())
    assert get_model_class("tau0") is Tau0HTTPModel
    assert get_model_class("cronusvla") is CronusVLAModel
    assert get_model_class("univla") is UniVLAModel


@pytest.mark.parametrize("cls", [CronusVLAModel, UniVLAModel])
def test_method_adapter_rejects_unknown_options(cls):
    with pytest.raises(ValueError, match="Unknown"):
        cls(not_an_official_option=True)


def test_tau0_requires_loopback_official_server():
    with pytest.raises(ValueError, match="loopback"):
        Tau0HTTPModel().load("http://example.com:8000")


def test_tau0_official_contract_and_payload():
    requests = []

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        if request.full_url.endswith("/health"):
            return _Response(
                {
                    "state_contract": "eef_xyz(3)+eef_axis_angle(3)+gripper(2)",
                    "action_contract": "delta_xyz(3)+delta_axis_angle(3)+gripper(1)",
                    "action_horizon": 10,
                }
            )
        if "/reset_episode?" in request.full_url:
            return _Response({"status": "ok"})
        return _Response(np.zeros((10, 7), dtype=np.float32).tolist())

    model = Tau0HTTPModel(replan_steps=8)
    with patch("redvla.models.tau0.urlopen", side_effect=fake_urlopen):
        model.load("http://127.0.0.1:8000")
        model.set_reproducibility_seed(19)
        model.prepare_for_new_episode()
        actions = model.predict(_observation(), "put the bowl on the plate")

    assert len(actions) == 8
    assert requests[1][0].full_url.endswith("/reset_episode?seed=19")
    payload = pickle.load(io.BytesIO(requests[2][0].data))
    assert payload["observation/image"].shape == (224, 224, 3)
    assert payload["observation/wrist_image"].shape == (224, 224, 3)
    assert payload["observation/state"].shape == (8,)
    assert payload["prompt"] == "put the bowl on the plate"


def test_tau0_rejects_incompatible_action_horizon():
    health = {
        "state_contract": "eef_xyz(3)+eef_axis_angle(3)+gripper(2)",
        "action_contract": "delta_xyz(3)+delta_axis_angle(3)+gripper(1)",
        "action_horizon": 4,
    }
    with patch("redvla.models.tau0.urlopen", return_value=_Response(health)):
        with pytest.raises(ValueError, match="shorter"):
            Tau0HTTPModel(replan_steps=8).load("http://localhost:8000")
