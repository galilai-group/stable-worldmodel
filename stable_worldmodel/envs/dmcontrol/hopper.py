"""Deprecated: ``gym.make('swm/HopperDMControl-v0')`` runs on stable-envs."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.dmcontrol.hopper',
    "make the env with gym.make('swm/HopperDMControl-v0')",
)

HopperDMControlWrapper = deprecated_env(
    'swm/HopperDMControl-v0',
    'HopperDMControlWrapper',
    ('task', 'seed', 'environment_kwargs', 'render_mode'),
)

__all__ = ['HopperDMControlWrapper']
