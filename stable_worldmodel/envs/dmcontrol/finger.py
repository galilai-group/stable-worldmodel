"""Deprecated: ``gym.make('swm/FingerDMControl-v0')`` runs on stable-envs."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.dmcontrol.finger',
    "make the env with gym.make('swm/FingerDMControl-v0')",
)

FingerDMControlWrapper = deprecated_env(
    'swm/FingerDMControl-v0',
    'FingerDMControlWrapper',
    ('task', 'seed', 'environment_kwargs', 'render_mode'),
)

__all__ = ['FingerDMControlWrapper']
