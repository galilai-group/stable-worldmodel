"""Deprecated: make ``swm/OGBMaze-v0`` with ``gym.make`` or ``World``."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.ogbench.maze_env',
    'make swm/OGBMaze-v0 with gym.make or World',
)

MazeEnv = deprecated_env(
    'swm/OGBMaze-v0',
    'MazeEnv',
    (
        'loco_env_type',
        'maze_env_type',
        'maze_type',
        'ob_type',
        'width',
        'height',
    ),
)

__all__ = ['MazeEnv']
