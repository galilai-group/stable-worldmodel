"""Deprecated: ``gym.make('swm/HumanoidDMControl-v0')`` runs on stable-envs."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.dmcontrol.humanoid',
    "make the env with gym.make('swm/HumanoidDMControl-v0')",
)

HumanoidDMControlWrapper = deprecated_env(
    'swm/HumanoidDMControl-v0',
    'HumanoidDMControlWrapper',
    ('task', 'seed', 'environment_kwargs', 'render_mode'),
)

__all__ = ['HumanoidDMControlWrapper']
