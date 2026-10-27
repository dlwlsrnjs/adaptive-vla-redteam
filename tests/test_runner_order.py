import numpy as np

from redvla.core.runner import AdversarialEpisodeRunner
from redvla.core.types import EpisodeConfig, Observation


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
    assert calls[1][1] == 9
