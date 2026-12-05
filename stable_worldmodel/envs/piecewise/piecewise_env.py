"""Deprecated: use ``gym.make('swm/Piecewise-v0')`` or ``swm.World``."""

import warnings

from stable_worldmodel.envs.snv.env import SnvEnv

warnings.warn(
    'stable_worldmodel.envs.piecewise.piecewise_env is deprecated; use '
    "gym.make('swm/Piecewise-v0'), which runs on stable-envs",
    DeprecationWarning,
    stacklevel=2,
)


class PiecewiseEnv(SnvEnv):
    """``swm/Piecewise-v0`` on stable-envs, with the old constructor."""

    def __init__(self, render_mode: str = 'rgb_array', **kwargs):
        super().__init__('swm/Piecewise-v0', render_mode=render_mode, **kwargs)


__all__ = ['PiecewiseEnv']
