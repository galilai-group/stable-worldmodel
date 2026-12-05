"""Deprecated: ``gym.make('swm/PendulumDMControl-v0')`` runs on stable-envs."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.dmcontrol.pendulum',
    "make the env with gym.make('swm/PendulumDMControl-v0')",
)

PendulumDMControlWrapper = deprecated_env(
    'swm/PendulumDMControl-v0',
    'PendulumDMControlWrapper',
    ('seed', 'environment_kwargs', 'render_mode'),
)

__all__ = ['PendulumDMControlWrapper']
