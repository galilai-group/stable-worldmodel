"""Deprecated: use ``gym.make('swm/SimplePointMaze-v0')`` or ``swm.World``."""

import warnings

from stable_worldmodel.envs.snv.env import SnvEnv

warnings.warn(
    'stable_worldmodel.envs.simple_point_maze is deprecated; use '
    "gym.make('swm/SimplePointMaze-v0'), which runs on stable-envs",
    DeprecationWarning,
    stacklevel=2,
)


class SimplePointMazeEnv(SnvEnv):
    """``swm/SimplePointMaze-v0`` on stable-envs, with the old
    constructor."""

    def __init__(self, render_mode: str = 'rgb_array', **kwargs):
        super().__init__(
            'swm/SimplePointMaze-v0', render_mode=render_mode, **kwargs
        )


__all__ = ['SimplePointMazeEnv']
