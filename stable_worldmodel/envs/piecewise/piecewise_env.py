"""Deprecated: make ``swm/Piecewise-v0`` with ``gym.make``."""

from stable_worldmodel.envs.snv import deprecated_env, deprecated_module

deprecated_module(__name__, "make the env with gym.make('swm/Piecewise-v0')")

PiecewiseEnv = deprecated_env(
    'swm/Piecewise-v0',
    'PiecewiseEnv',
    ('render_mode', 'render_target', 'grid_n', 'init_value'),
)

__all__ = ['PiecewiseEnv']
