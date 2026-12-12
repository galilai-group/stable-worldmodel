"""The ``swm/Piecewise-v0`` env, with the arguments of the SWM class."""

from stable_worldmodel.envs.snv import env_class

PiecewiseEnv = env_class(
    'swm/Piecewise-v0',
    'PiecewiseEnv',
    ('render_mode', 'render_target', 'grid_n', 'init_value'),
)

__all__ = ['PiecewiseEnv']
