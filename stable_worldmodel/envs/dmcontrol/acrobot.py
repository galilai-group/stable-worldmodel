"""Deprecated: ``gym.make('swm/AcrobotDMControl-v0')`` runs on stable-envs."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.dmcontrol.acrobot',
    "make the env with gym.make('swm/AcrobotDMControl-v0')",
)

AcrobotDMControlWrapper = deprecated_env(
    'swm/AcrobotDMControl-v0',
    'AcrobotDMControlWrapper',
    ('seed', 'environment_kwargs', 'render_mode'),
)

__all__ = ['AcrobotDMControlWrapper']
