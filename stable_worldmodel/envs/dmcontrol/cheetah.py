"""Deprecated: ``gym.make('swm/CheetahDMControl-v0')`` runs on stable-envs."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.dmcontrol.cheetah',
    "make the env with gym.make('swm/CheetahDMControl-v0')",
)

CheetahDMControlWrapper = deprecated_env(
    'swm/CheetahDMControl-v0',
    'CheetahDMControlWrapper',
    ('task', 'seed', 'environment_kwargs', 'render_mode'),
)

__all__ = ['CheetahDMControlWrapper']
