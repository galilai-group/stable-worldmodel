"""Deprecated: make ``swm/PFRocketLanding-v0`` with ``gym.make`` or
``swm.World``; it runs on stable-envs."""

import warnings

warnings.warn(
    'stable_worldmodel.envs.rocket_landing.pyflyt_rocketlanding is '
    "deprecated; use gym.make('swm/PFRocketLanding-v0') or swm.World",
    DeprecationWarning,
    stacklevel=2,
)


def RocketLandingEnv(**kwargs):
    """The ``swm/PFRocketLanding-v0`` env on stable-envs.

    Args:
        **kwargs: Constructor arguments of the SWM env.
    """
    from stable_worldmodel.envs.snv import SnvEnv

    return SnvEnv('swm/PFRocketLanding-v0', **kwargs)


__all__ = ['RocketLandingEnv']
