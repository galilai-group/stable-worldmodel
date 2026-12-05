"""Deprecated: ``gym.make('swm/QuadrupedDMControl-v0')`` runs on stable-envs."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.dmcontrol.quadruped',
    "make the env with gym.make('swm/QuadrupedDMControl-v0')",
)

QuadrupedDMControlWrapper = deprecated_env(
    'swm/QuadrupedDMControl-v0',
    'QuadrupedDMControlWrapper',
    ('task', 'seed', 'environment_kwargs', 'render_mode'),
)

__all__ = ['QuadrupedDMControlWrapper']
