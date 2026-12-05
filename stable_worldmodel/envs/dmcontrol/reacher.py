"""Deprecated: ``gym.make('swm/ReacherDMControl-v0')`` runs on stable-envs."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.dmcontrol.reacher',
    "make the env with gym.make('swm/ReacherDMControl-v0')",
)

ReacherDMControlWrapper = deprecated_env(
    'swm/ReacherDMControl-v0',
    'ReacherDMControlWrapper',
    ('task', 'seed', 'environment_kwargs', 'render_mode'),
)

__all__ = ['ReacherDMControlWrapper']
