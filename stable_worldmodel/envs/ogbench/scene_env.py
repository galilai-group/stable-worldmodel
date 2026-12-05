"""Deprecated: make ``swm/OGBScene-v0`` with ``gym.make`` or ``World``."""

import warnings

from stable_worldmodel.envs.snv import SnvEnv

warnings.warn(
    'stable_worldmodel.envs.ogbench.scene_env is deprecated; make '
    'swm/OGBScene-v0 with gym.make or World',
    DeprecationWarning,
    stacklevel=2,
)


class SceneEnv(SnvEnv):
    """``swm/OGBScene-v0`` on stable-envs; it takes the arguments of the id."""

    def __init__(self, render_mode='rgb_array', **kwargs):
        super().__init__('swm/OGBScene-v0', render_mode=render_mode, **kwargs)


__all__ = ['SceneEnv']
