"""The ``swm/OGBMaze-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.snv import env_class

MazeEnv = env_class(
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
