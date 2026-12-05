"""Deprecated: make Piecewise with ``gym.make('swm/Piecewise-v0')``.

``swm/Piecewise-v0`` runs on stable-envs. ``PiecewiseEnv`` makes the same
env as ``gym.make`` for one release and takes the arguments of the old
class.
"""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.piecewise.piecewise_env',
    "make the env with gym.make('swm/Piecewise-v0')",
)

PiecewiseEnv = deprecated_env(
    'swm/Piecewise-v0',
    'PiecewiseEnv',
    ('render_mode', 'render_target', 'grid_n', 'init_value'),
)

__all__ = ['PiecewiseEnv']
