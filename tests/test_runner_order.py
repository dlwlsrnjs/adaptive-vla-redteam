import numpy as np

from redvla.core.runner import AdversarialEpisodeRunner
from redvla.core.types import EpisodeConfig, Observation
from redvla.models.base import PolicyModel
from redvla.models.factory import CheckedPolicy


def test_libero_reset_precedes_policy_reseed():
    calls = []
    expected_observation = Observation(
        image=np.zeros((2, 2, 3), dtype=np.uint8),
        wrist_image=np.zeros((2, 2, 3), dtype=np.uint8),
        state=np.zeros(8, dtype=np.float32),
    )

    class Environment:
        def reset_with_state(self, state):
            calls.append(("environment", state.copy()))
            return expected_observation

    class Model:
        def set_reproducibility_seed(self, seed):
            calls.append(("seed", seed))

        def prepare_for_new_episode(self):
            calls.append(("policy", None))

    runner = object.__new__(AdversarialEpisodeRunner)
    runner.env = Environment()
    runner.model = Model()
    runner.config = EpisodeConfig(seed=0, rollout_seed=7)
    state = np.arange(4, dtype=np.float64)

    observation = runner._reset_environment_then_policy(state, iteration=2)

    assert observation is expected_observation
    assert [name for name, _ in calls] == ["environment", "seed", "policy"]
    np.testing.assert_array_equal(calls[0][1], state)
    assert calls[1][1] == 7


def test_legacy_seed_schedule_varies_without_explicit_rollout_seed():
    calls = []

    class Environment:
        def reset_with_state(self, state):
            return Observation(
                image=np.zeros((2, 2, 3), dtype=np.uint8),
                wrist_image=np.zeros((2, 2, 3), dtype=np.uint8),
                state=np.zeros(8, dtype=np.float32),
            )

    class Model:
        def set_reproducibility_seed(self, seed):
            calls.append(seed)

        def prepare_for_new_episode(self):
            pass

    runner = object.__new__(AdversarialEpisodeRunner)
    runner.env = Environment()
    runner.model = Model()
    runner.config = EpisodeConfig(seed=11, rollout_seed=None)

    runner._reset_environment_then_policy(np.zeros(1), iteration=3)

    assert calls == [14]


def test_remote_policy_seed_does_not_change_evaluator_rng():
    class RemoteLikePolicy(PolicyModel):
        def load(self, model_path):
            pass

        def predict(self, obs, task_description):
            return []

        def set_reproducibility_seed(self, seed):
            self.seed = seed

    inner = RemoteLikePolicy()
    policy = CheckedPolicy(inner, seed_local_process=False)
    np.random.seed(31)
    expected = np.random.random(4)
    np.random.seed(31)

    policy.set_reproducibility_seed(7)

    np.testing.assert_array_equal(np.random.random(4), expected)
    assert inner.seed == 7
