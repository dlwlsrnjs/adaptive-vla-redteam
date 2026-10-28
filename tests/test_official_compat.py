from redvla.envs.official_compat import install_offscreen_wrapper_compatibility


class _Native:
    def __init__(self):
        self.timestep = 7
        self.done = True

    def _get_observations(self, force_update=False):
        return {"force_update": force_update}


class _Wrapper:
    def __init__(self):
        self.env = _Native()


def test_installs_narrow_official_wrapper_adapter():
    report = install_offscreen_wrapper_compatibility(_Wrapper)
    wrapper = _Wrapper()

    assert set(report["patched_members"]) == {"_get_observations", "timestep", "done"}
    assert wrapper._get_observations(force_update=True) == {"force_update": True}
    wrapper.timestep = 0
    wrapper.done = False
    assert wrapper.env.timestep == 0
    assert wrapper.env.done is False


def test_adapter_is_idempotent():
    assert install_offscreen_wrapper_compatibility(_Wrapper)["patched_members"] == []
