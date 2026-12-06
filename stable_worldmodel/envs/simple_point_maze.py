"""Deprecated: make SimplePointMaze with
``gym.make('swm/SimplePointMaze-v0')``.

``swm/SimplePointMaze-v0`` runs on stable-envs. ``SimplePointMazeEnv``
makes the same env as ``gym.make`` for one release and takes the
arguments of the old class.
"""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.simple_point_maze',
    "make the env with gym.make('swm/SimplePointMaze-v0')",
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
