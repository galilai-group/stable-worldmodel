"""Deprecated: ``gym.make('swm/ManipulatorDMControl-v0')`` runs on stable-envs."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.dmcontrol.manipulator',
    "make the env with gym.make('swm/ManipulatorDMControl-v0')",
)

ManipulatorDMControlWrapper = deprecated_env(
    'swm/ManipulatorDMControl-v0',
    'ManipulatorDMControlWrapper',
    ('seed', 'environment_kwargs', 'render_mode'),
)

__all__ = ['ManipulatorDMControlWrapper']
