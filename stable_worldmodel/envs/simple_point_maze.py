"""Deprecated: make ``swm/SimplePointMaze-v0`` with ``gym.make``."""

from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(
    __name__, "make the env with gym.make('swm/SimplePointMaze-v0')"
)

SimplePointMazeEnv = deprecated_env(
    'swm/SimplePointMaze-v0',
    'SimplePointMazeEnv',
    (
        'max_walls',
        'min_walls',
        'wall_min_size',
        'wall_max_size',
        'render_mode',
        'show_goal',
    ),
)

__all__ = ['SimplePointMazeEnv']
