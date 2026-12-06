"""Deprecated: ``gym.make('swm/WalkerDMControl-v0')`` runs on stable-envs."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.dmcontrol.walker',
    "make the env with gym.make('swm/WalkerDMControl-v0')",
)

WalkerDMControlWrapper = deprecated_env(
    'swm/WalkerDMControl-v0',
    'WalkerDMControlWrapper',
    ('task', 'seed', 'environment_kwargs', 'render_mode'),
)

__all__ = ['WalkerDMControlWrapper']
