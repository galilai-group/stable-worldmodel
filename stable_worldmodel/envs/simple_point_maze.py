"""The ``swm/SimplePointMaze-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.snv import env_class

SimplePointMazeEnv = env_class(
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
