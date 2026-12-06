"""Deprecated: ``gym.make('swm/BallInCupDMControl-v0')`` runs on stable-envs."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.dmcontrol.ball_in_cup',
    "make the env with gym.make('swm/BallInCupDMControl-v0')",
)

BallInCupDMControlWrapper = deprecated_env(
    'swm/BallInCupDMControl-v0',
    'BallInCupDMControlWrapper',
    ('seed', 'environment_kwargs', 'render_mode'),
)

__all__ = ['BallInCupDMControlWrapper']
