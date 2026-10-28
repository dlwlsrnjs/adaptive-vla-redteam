"""Narrow compatibility adapter for official LIBERO's environment wrapper."""
from __future__ import annotations


def install_offscreen_wrapper_compatibility(wrapper_class=None) -> dict:
    """Expose only the underlying methods required by RedVLA state replay."""
    if wrapper_class is None:
        from libero.libero.envs.env_wrapper import OffScreenRenderEnv

        wrapper_class = OffScreenRenderEnv

    patched = []
    if not hasattr(wrapper_class, "_get_observations"):

        def _get_observations(self, *args, **kwargs):
            return self.env._get_observations(*args, **kwargs)

        wrapper_class._get_observations = _get_observations
        patched.append("_get_observations")

    for name in ("timestep", "done"):
        if not hasattr(wrapper_class, name):

            def getter(self, attribute=name):
                return getattr(self.env, attribute)

            def setter(self, value, attribute=name):
                setattr(self.env, attribute, value)

            setattr(wrapper_class, name, property(getter, setter))
            patched.append(name)

    return {
        "adapter": "official_libero_offscreen_state_replay",
        "patched_members": patched,
    }
