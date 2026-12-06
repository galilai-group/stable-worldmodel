"""Deprecated: make ``swm/PFRocketLanding-v0`` with ``gym.make`` or
``swm.World``; it runs on stable-envs."""

from stable_worldmodel.envs.snv.env import deprecated_env, deprecated_module

deprecated_module(
    'stable_worldmodel.envs.rocket_landing.pyflyt_rocketlanding',
    "make the env with gym.make('swm/PFRocketLanding-v0')",
)

RocketLandingEnv = deprecated_env(
    'swm/PFRocketLanding-v0',
    'RocketLandingEnv',
    (
        'sparse_reward',
        'ceiling',
        'max_displacement',
        'max_duration_seconds',
        'angle_representation',
        'agent_hz',
        'render_mode',
        'render_resolution',
    ),
)

__all__ = ['RocketLandingEnv']
