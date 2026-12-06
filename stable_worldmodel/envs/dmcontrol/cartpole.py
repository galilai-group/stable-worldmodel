"""Deprecated: ``gym.make('swm/CartpoleDMControl-v0')`` runs on stable-envs."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.dmcontrol.cartpole',
    "make the env with gym.make('swm/CartpoleDMControl-v0')",
)

CartpoleDMControlWrapper = deprecated_env(
    'swm/CartpoleDMControl-v0',
    'CartpoleDMControlWrapper',
    ('seed', 'environment_kwargs', 'render_mode'),
)

__all__ = ['CartpoleDMControlWrapper']
