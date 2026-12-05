"""Deprecated: make the ``swm/Fetch*`` ids with ``gym.make`` or
``swm.World``; they run on stable-envs."""

import warnings

from stable_worldmodel.envs.snv.fetch import (
    FETCH_DEFAULT_VARIATIONS as DEFAULT_VARIATIONS,
)

warnings.warn(
    'stable_worldmodel.envs.gymnasium_robotics is deprecated; use '
    "gym.make('swm/FetchPush-v3') or swm.World with a swm/Fetch* id",
    DeprecationWarning,
    stacklevel=2,
)


def FetchWrapper(env_id, flatten=True, **kwargs):
    """The ``swm/Fetch*`` env of a Gymnasium-Robotics id, on stable-envs.

    Args:
        env_id: ``FetchReach-v4``, ``FetchPush-v4``, ``FetchSlide-v4``,
            ``FetchPickAndPlace-v4`` or one of their ``Dense`` ids.
        flatten: Whether the observation is flat, or the dict observation.
        **kwargs: Other constructor arguments of the SWM wrapper.
    """
    from stable_worldmodel.envs.snv import RECORDS, SnvEnv

    swm_id = f'swm/{str(env_id).removesuffix("-v4")}-v3'
    if swm_id not in RECORDS:
        swm_id = 'swm/FetchReach-v3'
    return SnvEnv(swm_id, env_id=env_id, flatten=flatten, **kwargs)


__all__ = ['DEFAULT_VARIATIONS', 'FetchWrapper']
